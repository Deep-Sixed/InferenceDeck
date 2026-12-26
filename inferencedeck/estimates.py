from __future__ import annotations

import math
import os
import re
from typing import Any


QUANT_FACTORS = {
    "Q2": 1.28,
    "Q3": 1.16,
    "Q4": 1.0,
    "IQ4": 1.0,
    "Q5": 0.9,
    "Q6": 0.78,
    "Q8": 0.62,
    "F16": 0.42,
    "BF16": 0.42,
    "F32": 0.24,
}

# Bytes per element, from llama.cpp block sizes (block of 32 elements):
# q8_0 = 34/32, q5_1 = 24/32, q5_0 = 22/32, q4_1 = 20/32, q4_0 = iq4_nl = 18/32.
CACHE_BYTES = {
    "F32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "Q8_0": 1.0625,
    "Q5_1": 0.75,
    "Q5_0": 0.6875,
    "Q4_1": 0.625,
    "Q4_0": 0.5625,
    "IQ4_NL": 0.5625,
}

# Fallback KV-cache scaling when exact GGUF dims are unavailable. The exact
# size is ``ctx * n_layer * n_head_kv * head_dim * bytes_per_elem`` (per K and
# V); without those dims we approximate KV elements/token as a fraction of the
# parameter count. ~0.012 lands between dense attention (~0.036) and heavy GQA
# (~0.005) for a mid-range guess. Prefer _kv_dims() whenever a GGUF path exists.
KV_FALLBACK_FACTOR = 0.012

# CUDA/cuDNN runtime context, memory pools, and cuBLAS handles allocated once at
# model-load time — independent of model or context size. Typical 200-400 MiB on
# NVIDIA consumer GPUs; folded into the accelerator estimate.
_CUDA_CONTEXT_OVERHEAD_MIB = 300.0

# GGUF tensor name patterns that reveal n_layer
_N_LAYER_PATTERNS = [
    r"\.h\[(\d+)\]\.",
    r"transformer\.layer\.(\d+)\.",
    r"model\.layers\.(\d+)\.",
    r"blk\.(\d+)\.",
    r"block\.(\d+)\.",
]


def _gguf_field_value(field):
    """Extract a scalar (int or str) value from a GGUF ReaderField.

    Prefers the typed ``field.contents()`` accessor so short strings (e.g. an
    architecture name like ``"gemma4"``) aren't misread as integers. Falls back
    to a type-aware byte decode on older gguf builds that lack ``contents()``.
    """
    if field is None:
        return None
    types = getattr(field, "types", None) or []
    try:
        import gguf as _gguf
        # Arrays/per-layer fields aren't scalars we can use here.
        if types and types[0] == _gguf.GGUFValueType.ARRAY:
            return None
        is_string = bool(types) and types[0] == _gguf.GGUFValueType.STRING
    except Exception:
        is_string = False

    contents = getattr(field, "contents", None)
    if callable(contents):
        try:
            value = contents()
        except Exception:
            value = None
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip("\x00")
        if value is not None:
            return value

    if not field.parts:
        return None
    last_part = field.parts[-1]
    if hasattr(last_part, "tobytes"):
        raw = last_part.tobytes()
        if not raw:
            return None
        if is_string:
            return raw.decode("utf-8", errors="replace").strip("\x00")
        if len(raw) <= 8:
            return int.from_bytes(raw, "little")
        return raw.decode("utf-8", errors="replace").strip("\x00")
    return None


def _extract_n_layer(reader, arch: str | None) -> int | None:
    """Number of transformer layers from an already-open GGUF reader.

    Tries architecture-specific KV keys (e.g. 'llama.block_count'), then falls
    back to scanning tensor names for the highest layer index.
    """
    if arch:
        for key_suffix in ("block_count", "n_layer"):
            val = _gguf_field_value(reader.get_field(f"{arch}.{key_suffix}"))
            if isinstance(val, int) and val > 0:
                return val
    max_layer = -1
    for tensor in reader.tensors:
        name = tensor.name
        for pattern in _N_LAYER_PATTERNS:
            m = re.search(pattern, name)
            if m:
                idx = int(m.group(1))
                if idx > max_layer:
                    max_layer = idx
                break
    if max_layer >= 0:
        return max_layer + 1
    return None


def _kv_head_total(field, n_attn_layers: int | None, n_head_fallback) -> int | None:
    """Total KV heads summed across all *attention* layers.

    ``head_count_kv`` is a scalar for plain GQA but a per-layer array for mixed
    local/global attention (e.g. Gemma alternates wide and narrow KV layers).
    For an array we sum the per-layer counts; for a scalar we multiply by the
    attention-layer count. Falls back to ``n_head`` (full MHA) only when nothing
    usable is found.
    """
    if field is not None:
        types = getattr(field, "types", None) or []
        try:
            import gguf as _gguf
            is_array = bool(types) and types[0] == _gguf.GGUFValueType.ARRAY
        except Exception:
            is_array = False
        contents = getattr(field, "contents", None)
        if is_array and callable(contents):
            try:
                values = [int(x) for x in contents()]
            except Exception:
                values = []
            total = sum(v for v in values if v > 0)
            if total > 0:
                return total
    scalar = _gguf_field_value(field)
    if not isinstance(scalar, int) or scalar <= 0:
        scalar = n_head_fallback
    if isinstance(scalar, int) and scalar > 0 and isinstance(n_attn_layers, int) and n_attn_layers > 0:
        return n_attn_layers * scalar
    return None


def _extract_n_attn_layers(reader, arch: str | None, n_layer: int | None) -> int | None:
    """Number of layers that contribute to the KV cache.

    Hybrid SSM+attention architectures (e.g. Qwen3.5, Jamba) interleave standard
    attention layers with pure SSM/Mamba layers that use a fixed-size recurrent
    state instead of a growing KV cache. Only the attention layers grow VRAM with
    context length, so the KV-cache multiplier must use the attention-layer count,
    not the total block count.

    Detection priority:
    1. Architecture-specific interval metadata (``full_attention_interval``).
    2. Tensor scan: count layers with explicit ``attn_k.weight`` / ``attn_v.weight``
       tensors. SSM-only layers lack these.
    3. Fall back to ``n_layer`` (standard all-attention architecture).
    """
    if arch:
        val = _gguf_field_value(reader.get_field(f"{arch}.full_attention_interval"))
        if isinstance(val, int) and val > 1 and isinstance(n_layer, int) and n_layer > 0:
            result = n_layer // val
            if result > 0:
                return result

    attn_layers: set[int] = set()
    for tensor in reader.tensors:
        name = tensor.name
        if name.endswith(".attn_k.weight") or name.endswith(".attn_v.weight"):
            m = re.search(r"(?:blk|block)\.(\d+)\.", name)
            if m:
                attn_layers.add(int(m.group(1)))
    if attn_layers:
        return len(attn_layers)

    return n_layer


def _extract_kv_dims(reader, arch: str | None, n_layer: int | None) -> tuple[int, int, int] | None:
    """Read (total_kv_heads, k_dim, v_dim) from an already-open GGUF reader.

    Each decoded token stores, across all attention layers, ``total_kv_heads *
    k_dim`` key elements and ``total_kv_heads * v_dim`` value elements;
    ``total_kv_heads`` folds in the attention-layer count and any per-layer GQA
    variation. Returns ``None`` when attention metadata is missing or implausible.
    """
    if not isinstance(arch, str) or not arch:
        return None

    def _scalar(suffix: str):
        return _gguf_field_value(reader.get_field(f"{arch}.{suffix}"))

    n_head = _scalar("attention.head_count")
    n_embd = _scalar("embedding_length")
    k_dim = _scalar("attention.key_length")
    v_dim = _scalar("attention.value_length")
    n_attn_layers = _extract_n_attn_layers(reader, arch, n_layer)
    total_kv_heads = _kv_head_total(
        reader.get_field(f"{arch}.attention.head_count_kv"), n_attn_layers, n_head
    )
    head_dim = None
    if isinstance(n_embd, int) and isinstance(n_head, int) and n_head > 0:
        head_dim = n_embd // n_head
    if not isinstance(k_dim, int) or k_dim <= 0:
        k_dim = head_dim
    if not isinstance(v_dim, int) or v_dim <= 0:
        v_dim = head_dim

    dims = (total_kv_heads, k_dim, v_dim)
    if not all(isinstance(x, int) and x > 0 for x in dims):
        return None
    # Reject implausible values (likely a misread field).
    if total_kv_heads > 200000 or k_dim > 4096 or v_dim > 4096:
        return None
    return dims


# Reading a GGUF header is slow (5-11s per multi-GB file: the reader parses every
# tensor's metadata), so we read each file at most once per process and persist
# the tiny result. ``_gguf_meta_mem`` caches within a process; the on-disk cache
# (keyed by size+mtime) survives restarts, so a profiles refresh never re-parses.
_GGUF_META_CACHE_FILENAME = "gguf_meta_cache.json"
_KV_META_CACHE_VERSION = 2  # bump when kv_dims computation changes to invalidate stale entries
# path -> (signature, n_layer, kv_dims, supports_tools, n_ctx_train, info)
_gguf_meta_mem: dict[str, tuple[tuple[int, int], int | None, tuple | None, bool | None, int | None, dict[str, Any] | None]] = {}

# Substrings that, in a GGUF chat template, indicate the model was trained to emit
# tool calls (Qwen/Hermes use ``tool_call`` + a ``tools`` list; Mistral/Devstral use
# ``[TOOL_CALLS]``). When present, llama.cpp needs ``--jinja`` to parse them, so we
# recommend turning jinja on. Matched case-insensitively against the template text.
_TOOL_TEMPLATE_MARKERS = ("tool_call", "[tool_calls]", "tool_calls", "toolcall")


def _template_supports_tools(template: Any) -> bool:
    if not isinstance(template, str) or not template:
        return False
    lowered = template.lower()
    return any(marker in lowered for marker in _TOOL_TEMPLATE_MARKERS)


def _file_signature(model_path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(model_path)
        return (st.st_size, int(st.st_mtime))
    except OSError:
        return None


def _meta_cache_file():
    try:
        from .paths import cache_dir
        return cache_dir() / _GGUF_META_CACHE_FILENAME
    except Exception:
        return None


def _load_meta_cache() -> dict[str, Any]:
    path = _meta_cache_file()
    if not path or not path.is_file():
        return {}
    try:
        import json
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("_version", 1) != _KV_META_CACHE_VERSION:
            return {}
        return data
    except Exception:
        return {}


def _store_meta_cache(
    model_path: str,
    sig: tuple[int, int],
    n_layer: int | None,
    kv_dims: tuple | None,
    supports_tools: bool | None,
    n_ctx_train: int | None = None,
    info: dict[str, Any] | None = None,
) -> None:
    path = _meta_cache_file()
    if not path:
        return
    try:
        import json
        data = _load_meta_cache()
        data["_version"] = _KV_META_CACHE_VERSION
        data[str(model_path)] = {
            "size": sig[0],
            "mtime": sig[1],
            "n_layer": n_layer,
            "kv_dims": list(kv_dims) if kv_dims else None,
            "supports_tools": supports_tools,
            "n_ctx_train": n_ctx_train,
            "info": info,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _model_info(reader: Any, arch: str | None) -> dict[str, Any]:
    """Capability hints from GGUF header fields (see capabilities.py)."""

    def value(key: str) -> Any:
        return _gguf_field_value(reader.get_field(key))

    info: dict[str, Any] = {"arch": arch}
    if arch:
        context_length = value(f"{arch}.context_length")
        if isinstance(context_length, int) and context_length > 0:
            info["context_length"] = context_length
        # llama.cpp pooling types: 0 none, 1 mean, 2 cls, 3 last, 4 rank.
        pooling = value(f"{arch}.pooling_type")
        if isinstance(pooling, int):
            info["pooling_type"] = pooling
        causal = value(f"{arch}.attention.causal")
        if isinstance(causal, (bool, int)):
            info["causal"] = bool(causal)
    # Multimodal projector (mmproj) files describe their encoders.
    for key, name in (("clip.has_vision_encoder", "vision_encoder"), ("clip.has_audio_encoder", "audio_encoder")):
        flag = value(key)
        if isinstance(flag, (bool, int)):
            info[name] = bool(flag)
    return info


def _parse_gguf_meta(
    model_path: str,
) -> tuple[int | None, tuple | None, bool | None, int | None, dict[str, Any] | None]:
    """One GGUF reader pass: (n_layer, kv_dims, supports_tools, n_ctx_train, info). Empty on failure.

    ``supports_tools`` reads ``tokenizer.chat_template``, ``n_ctx_train`` reads
    ``{arch}.context_length`` and ``info`` the other capability fields, all from
    the same (slow) header pass we already do for dims, so none adds a GGUF read.
    """
    try:
        import gguf as _gguf
        reader = _gguf.GGUFReader(str(model_path))
        arch = _gguf_field_value(reader.get_field("general.architecture"))
        if not isinstance(arch, str):
            arch = None
        n_layer = _extract_n_layer(reader, arch)
        kv_dims = _extract_kv_dims(reader, arch, n_layer)
        template = _gguf_field_value(reader.get_field("tokenizer.chat_template"))
        supports_tools = _template_supports_tools(template)
        n_ctx_train = _gguf_field_value(reader.get_field(f"{arch}.context_length")) if arch else None
        if not isinstance(n_ctx_train, int) or n_ctx_train <= 0:
            n_ctx_train = None
        return (n_layer, kv_dims, supports_tools, n_ctx_train, _model_info(reader, arch))
    except Exception:
        return (None, None, None, None, None)


def _gguf_meta(model_path: str | None, parse: bool) -> tuple[int | None, tuple | None, bool | None, int | None]:
    """(n_layer, kv_dims, supports_tools, n_ctx_train); see ``_gguf_meta_full``."""
    return _gguf_meta_full(model_path, parse)[:4]  # type: ignore[return-value]


def gguf_model_info(model_path: str | None, probe: bool = False) -> dict[str, Any] | None:
    """Capability hints read from a GGUF header (arch, context_length, pooling_type,
    causal, vision/audio encoder for projector files); None when not (yet) known.

    With ``probe`` False, only cached values are returned and the GGUF is never opened.
    """
    return _gguf_meta_full(model_path, probe)[4]


def _gguf_meta_full(
    model_path: str | None, parse: bool
) -> tuple[int | None, tuple | None, bool | None, int | None, dict[str, Any] | None]:
    """Resolve (n_layer, kv_dims, supports_tools, n_ctx_train, info) for a GGUF via memory/disk cache.

    When ``parse`` is False, never opens the GGUF — returns cached values or
    all ``None`` so callers (e.g. the profiles-list fit badge) stay fast
    and fall back to heuristics. When True, parses once on a miss and persists the
    result for every later process.
    """
    if not model_path:
        return (None, None, None, None, None)
    key = str(model_path)
    sig = _file_signature(key)

    mem = _gguf_meta_mem.get(key)
    if mem and sig and mem[0] == sig:
        return mem[1:]

    if sig:
        disk = _load_meta_cache().get(key)
        if disk and disk.get("size") == sig[0] and disk.get("mtime") == sig[1]:
            # Older cache entries lack the tool flag, trained context or capability
            # info; re-parse to backfill them when a parsing caller asks, otherwise
            # serve them as-is. Only complete entries are memoized, so a later probe
            # can still backfill.
            complete = all(k in disk for k in ("supports_tools", "n_ctx_train", "info"))
            if complete or not parse:
                kv = tuple(disk["kv_dims"]) if disk.get("kv_dims") else None
                meta = (disk.get("n_layer"), kv, disk.get("supports_tools"), disk.get("n_ctx_train"), disk.get("info"))
                if complete:
                    _gguf_meta_mem[key] = (sig, *meta)
                return meta

    if not parse:
        # Don't cache the negative: a later parse=True call must still read it.
        return (None, None, None, None, None)

    # Padded so a parser returning fewer fields (older fakes in tests) still works.
    meta = (tuple(_parse_gguf_meta(key)) + (None,) * 5)[:5]
    if sig:
        _gguf_meta_mem[key] = (sig, *meta)
        _store_meta_cache(key, sig, *meta)
    return meta


def _read_gguf_n_layer(model_path: str | None) -> int | None:
    """Number of transformer layers (parses + caches on a miss)."""
    return _gguf_meta(model_path, parse=True)[0]


def _read_gguf_kv_dims(model_path: str | None) -> tuple[int, int, int] | None:
    """Exact (total_kv_heads, k_dim, v_dim) (parses + caches on a miss)."""
    return _gguf_meta(model_path, parse=True)[1]  # type: ignore[return-value]


def model_supports_tools(model_path: str | None, probe: bool = True) -> bool | None:
    """Whether the GGUF chat template advertises tool calling.

    ``True``/``False`` once known; ``None`` when the template can't be read. With
    ``probe`` False, never opens the GGUF (cache-only) so callers can stay fast.
    """
    return _gguf_meta(model_path, parse=probe)[2]


def model_context_length(model: dict[str, Any] | str | None, probe: bool = False) -> int | None:
    """The context length a model was trained for (GGUF ``{arch}.context_length``).

    ``None`` when unknown. With ``probe`` False, never opens the GGUF (cache-only).
    """
    if isinstance(model, str):
        path: str | None = model
    elif model:
        cached = _int_positive(model.get("n_ctx_train"))
        if cached:
            return cached
        path = model.get("path") or model.get("model_path")
    else:
        path = None
    return _gguf_meta(path, parse=probe)[3] if path else None


def _int_positive(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def recommend_jinja(model: dict[str, Any] | str | None, probe: bool = True) -> dict[str, Any]:
    """Recommend whether to launch with ``--jinja`` for a model.

    Tool-capable chat templates need jinja so llama.cpp parses tool calls with the
    model's own template; without it tool-capable models loop the same call forever.
    """
    if isinstance(model, str):
        path: str | None = model
    elif model:
        path = model.get("path") or model.get("model_path")
    else:
        path = None
    supports = model_supports_tools(path, probe=probe) if path else None
    if supports is True:
        return {"recommended": True, "reason": "chat template advertises tool calling; jinja is required to parse tool calls"}
    if supports is False:
        return {"recommended": False, "reason": "no tool-calling template detected; jinja not required"}
    return {"recommended": False, "reason": "couldn't read the chat template; left jinja off"}


def prime_model_meta(model: dict[str, Any] | None) -> None:
    """Parse and persist a model's GGUF dims so later fit badges are exact+fast."""
    if not model:
        return
    path = model.get("path") or model.get("model_path")
    if path:
        _gguf_meta(str(path), parse=True)


def _kv_dims(model: dict[str, Any] | None, probe: bool = False) -> tuple[int, int, int] | None:
    """Resolve exact KV-cache dimensions for a model dict, if discoverable.

    With ``probe`` False (the default, used by the profiles list), only returns
    cached dims — it never opens the GGUF, so the refresh can't block.
    """
    if not model:
        return None
    cached = model.get("kv_dims")
    if cached and len(cached) == 3 and all(isinstance(x, int) and x > 0 for x in cached):
        return tuple(cached)  # type: ignore[return-value]
    path = model.get("path") or model.get("model_path")
    if not path:
        return None
    return _gguf_meta(str(path), parse=probe)[1]  # type: ignore[return-value]


def _float_or_none(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _model_params_b(model: dict[str, Any] | None) -> float | None:
    if not model:
        return None
    direct = _float_or_none(model.get("params_b"))
    if direct:
        return direct
    text = " ".join(str(model.get(key, "")) for key in ["name", "path"])
    match = re.search(r"(?i)(\d+(?:\.\d+)?)\s*b\b", text)
    if match:
        return float(match.group(1))
    size_bytes = _float_or_none(model.get("size_bytes"))
    quant = str(model.get("quant") or "").upper()
    if size_bytes:
        bits = 4.8
        if quant.startswith("Q5"):
            bits = 5.8
        elif quant.startswith("Q6"):
            bits = 6.8
        elif quant.startswith("Q8"):
            bits = 8.8
        elif quant in {"F16", "BF16"}:
            bits = 16.0
        elif quant == "F32":
            bits = 32.0
        return max((size_bytes * 8 / bits) / 1_000_000_000, 0.1)
    return None


def _model_size_mib(model: dict[str, Any] | None) -> float | None:
    size_bytes = _float_or_none((model or {}).get("size_bytes"))
    if size_bytes:
        return size_bytes / 1024 / 1024
    params_b = _model_params_b(model)
    quant = str((model or {}).get("quant") or "").upper()
    if not params_b:
        return None
    bits = 4.8
    if quant.startswith("Q5"):
        bits = 5.8
    elif quant.startswith("Q6"):
        bits = 6.8
    elif quant.startswith("Q8"):
        bits = 8.8
    elif quant in {"F16", "BF16"}:
        bits = 16.0
    elif quant == "F32":
        bits = 32.0
    return params_b * 1_000_000_000 * bits / 8 / 1024 / 1024


def _get_total_layers(model: dict[str, Any] | None) -> int | None:
    """Get the total number of layers from a model's GGUF file."""
    if not model:
        return None
    model_path = model.get("path") or model.get("model_path")
    if not model_path:
        return None
    # Check if we already have layer info cached
    if "n_layer" in model:
        return model.get("n_layer")
    return _read_gguf_n_layer(str(model_path))


def _quant_factor(model: dict[str, Any] | None, params: dict[str, Any]) -> float:
    quant = str((model or {}).get("quant") or "").upper()
    if not quant:
        cache = f"{params.get('cache_type_k', '')} {params.get('cache_type_v', '')}".upper()
        quant = cache
    for key, factor in QUANT_FACTORS.items():
        if key in quant:
            return factor
    return 0.92


def _gpu_factor(gpu_name: str) -> float:
    name = gpu_name.lower()
    if "5090" in name:
        return 1.2
    if "4090" in name or "6000" in name:
        return 1.0
    if "4080" in name or "3090" in name:
        return 0.76
    if "4070" in name or "3080" in name:
        return 0.58
    if "4060" in name or "3070" in name:
        return 0.43
    if "nvidia" in name or "rtx" in name:
        return 0.5
    if "radeon" in name or "amd" in name:
        return 0.36
    if "arc" in name or "intel" in name:
        return 0.28
    return 0.32


def _layer_fraction(params: dict[str, Any], model: dict[str, Any] | None = None) -> float:
    layers = params.get("gpu_layers", 999)
    if str(layers).lower() in {"all", "auto"}:
        return 1.0
    try:
        count = int(float(layers))
    except (TypeError, ValueError):
        return 1.0
    if count >= 999:
        return 1.0
    # Get actual layer count from GGUF file if available
    total_layers = _get_total_layers(model)
    if total_layers is not None and total_layers > 0:
        return max(0.0, min(1.0, count / total_layers))
    return max(0.0, min(1.0, count / 80))


def _cache_bytes(cache_type: Any) -> float:
    value = str(cache_type or "f16").upper()
    for key, bytes_per_value in CACHE_BYTES.items():
        if value == key or value.startswith(key):
            return bytes_per_value
    if value.startswith("Q8"):
        return 1.0625
    if value.startswith("Q6"):
        return 0.8125
    if value.startswith("Q5"):
        return 0.75
    if value.startswith("Q4") or value.startswith("IQ4"):
        return 0.5625
    return 2.0


def _mib(value: float | int | None) -> float | None:
    if value is None:
        return None
    return float(value) / 1024 / 1024


def _round_mib(value: float | None) -> int | None:
    if value is None:
        return None
    return int(round(value))


def _status_from_headroom(headroom_mib: float | None, capacity_mib: float | None, target_mib: float) -> str:
    if headroom_mib is None or capacity_mib is None or capacity_mib <= 0:
        return "unknown"
    if headroom_mib >= max(target_mib, capacity_mib * 0.12):
        return "good"
    if headroom_mib >= max(512.0, target_mib * 0.5):
        return "tight"
    return "near_limit"


def _worst_status(statuses: list[str]) -> str:
    order = {"unknown": 0, "good": 1, "tight": 2, "near_limit": 3}
    if not statuses:
        return "unknown"
    return max(statuses, key=lambda status: order.get(status, 0))


def _status_label(status: str) -> str:
    return {
        "good": "Good",
        "tight": "Tight",
        "near_limit": "Near Limit",
        "unknown": "Unknown",
    }.get(status, "Unknown")


def _gpu_capacity_mib(gpu: dict[str, Any]) -> float | None:
    return _mib(gpu.get("vram_free_bytes") or gpu.get("vram_total_bytes"))


def _split_shares(raw: Any, count: int) -> list[float] | None:
    """Normalized ``tensor_split`` proportions for ``count`` GPUs, or None (llama.cpp's default)."""
    if raw in (None, "", []):
        return None
    parts = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    try:
        values = [float(part) for part in parts if str(part).strip()]
    except (TypeError, ValueError):
        return None
    values = (values + [0.0] * count)[:count]
    total = sum(v for v in values if v > 0)
    if total <= 0:
        return None
    return [max(v, 0.0) / total for v in values]


def _accelerator_pool(params: dict[str, Any], hardware: dict[str, Any]) -> dict[str, Any]:
    """The GPUs a launch will spread the model over, and how much that split can hold.

    llama.cpp splits layers across every visible GPU by default, in proportion to
    free memory, so capacity is the sum. ``split_mode: none`` keeps to ``main_gpu``;
    ``device`` (e.g. ``CUDA0,CUDA1``) picks GPUs by index; ``tensor_split`` fixes the
    shares, and then the GPU that fills first bounds the total: min(capacity / share).
    Only discrete GPUs on the primary GPU's backend count.
    """
    primary = hardware.get("primary_gpu") or {}
    backend = primary.get("acceleration_backend")
    pool = [
        gpu for gpu in (hardware.get("gpus") or [primary])
        if gpu and not gpu.get("integrated") and gpu.get("acceleration_backend") == backend and _gpu_capacity_mib(gpu)
    ]
    single = {"gpus": [primary] if primary else [], "capacity_mib": _gpu_capacity_mib(primary) if primary else None}
    if len(pool) < 2:
        return single

    device = str(params.get("device", params.get("cuda_device")) or "").strip().lower()
    if device and device != "auto":
        indices = [int(m.group(1)) for m in (re.search(r"(\d+)$", part.strip()) for part in device.split(",")) if m]
        selected = [pool[i] for i in dict.fromkeys(indices) if 0 <= i < len(pool)]
        if not selected:
            return single
        pool = selected
    if str(params.get("split_mode") or "").strip().lower() == "none":
        try:
            main = int(params.get("main_gpu") or 0)
        except (TypeError, ValueError):
            main = 0
        pool = [pool[main] if 0 <= main < len(pool) else pool[0]]
    if len(pool) < 2:
        return {"gpus": pool, "capacity_mib": _gpu_capacity_mib(pool[0])}

    capacities = [_gpu_capacity_mib(gpu) or 0.0 for gpu in pool]
    shares = _split_shares(params.get("tensor_split"), len(pool))
    if shares:
        used = [(cap, share) for cap, share in zip(capacities, shares) if share > 0]
        pool = [gpu for gpu, share in zip(pool, shares) if share > 0]
        capacity = min(cap / share for cap, share in used)
    else:
        capacity = sum(capacities)
    return {"gpus": pool, "capacity_mib": capacity}


def _accelerator_label(gpus: list[dict[str, Any]]) -> str | None:
    names = [str(gpu.get("name") or "GPU") for gpu in gpus]
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    if len(set(names)) == 1:
        return f"{len(names)}x {names[0]}"
    return " + ".join(names)


def estimate_memory_fit(
    params: dict[str, Any],
    model: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    probe_model: bool = False,
) -> dict[str, Any]:
    """Estimate accelerator and RAM pressure for fit badges and live settings.

    ``probe_model`` controls whether exact KV dimensions may be read from the
    GGUF header on a cache miss. The default (False) keeps batch callers like the
    profiles-list refresh fast by using cached dims or a heuristic; explicit
    single-model paths (Smart Fit, live settings) pass True for exact sizing.
    """

    hardware = hardware or {}
    model_size_mib = _model_size_mib(model) or 0.0
    params_b = _model_params_b(model) or 13.0
    n_ctx_train = model_context_length(model, probe=probe_model)
    ctx = _float_or_none(params.get("ctx_size"))
    if ctx == 0 and n_ctx_train:
        # llama.cpp reads ``-c 0`` as "use the model's trained context".
        ctx = float(n_ctx_train)
    ctx = ctx or 4096.0
    batch = _float_or_none(params.get("batch_size")) or 512.0
    ubatch = _float_or_none(params.get("ubatch_size")) or min(batch, 512.0)
    layer_fraction = _layer_fraction(params, model)
    kv_offload = bool(params.get("kv_offload", True))
    op_offload = bool(params.get("op_offload", True))
    mmap = bool(params.get("mmap", True))
    target_mib = _float_or_none(params.get("fit_target_mib")) or _float_or_none(params.get("target_mib")) or 1024.0

    cache_k = _cache_bytes(params.get("cache_type_k"))
    cache_v = _cache_bytes(params.get("cache_type_v"))
    kv_dims = _kv_dims(model, probe=probe_model)
    if kv_dims is not None:
        total_kv_heads, k_dim, v_dim = kv_dims
        k_elems = total_kv_heads * k_dim
        v_elems = total_kv_heads * v_dim
        kv_cache_mib = ctx * (k_elems * cache_k + v_elems * cache_v) / 1024.0 / 1024.0
    else:
        avg_cache = (cache_k + cache_v) / 2.0
        kv_cache_mib = ctx * params_b * avg_cache * KV_FALLBACK_FACTOR
    compute_mib = 420.0 + min(batch, 4096.0) * 0.28 + min(ubatch, 2048.0) * 0.18
    if params.get("flash_attn", True):
        compute_mib *= 0.86
    compute_mib += min(ctx, 262144.0) / 262144.0 * 320.0

    accelerator_model_mib = model_size_mib * layer_fraction * 1.035
    host_model_mib = model_size_mib * (1.0 - layer_fraction) * 1.05
    if not mmap and model_size_mib:
        host_model_mib += model_size_mib * 0.35

    pool = _accelerator_pool(params, hardware)
    # Each GPU in a split carries its own runtime context and compute buffers.
    gpu_count = max(1, len(pool["gpus"]))

    accelerator_used_mib = 0.0
    if layer_fraction > 0:
        accelerator_used_mib += accelerator_model_mib
        accelerator_used_mib += _CUDA_CONTEXT_OVERHEAD_MIB * gpu_count
    if kv_offload and layer_fraction > 0:
        # KV lives with its layer: only the offloaded layers' share sits in VRAM.
        accelerator_used_mib += kv_cache_mib * layer_fraction
    if op_offload and layer_fraction > 0:
        accelerator_used_mib += compute_mib * gpu_count
    elif layer_fraction > 0:
        accelerator_used_mib += compute_mib * 0.35 * gpu_count

    host_used_mib = host_model_mib
    if not kv_offload or layer_fraction <= 0:
        host_used_mib += kv_cache_mib
    elif layer_fraction < 1.0:
        # Layers left on the CPU keep their share of the KV cache in host RAM.
        host_used_mib += kv_cache_mib * (1.0 - layer_fraction)
    if not op_offload:
        host_used_mib += compute_mib * 0.35
    elif layer_fraction <= 0:
        # Pure-CPU run: the compute buffers are allocated in system RAM.
        host_used_mib += compute_mib

    primary_gpu = hardware.get("primary_gpu") or {}
    memory = hardware.get("memory") or {}
    unified_memory = bool(memory.get("unified") or primary_gpu.get("unified_memory"))
    accelerator_capacity_mib = pool["capacity_mib"]
    if unified_memory and not accelerator_capacity_mib:
        accelerator_capacity_mib = _mib(memory.get("available_bytes") or memory.get("total_bytes"))
    ram_capacity_mib = _mib(memory.get("available_bytes") or memory.get("total_bytes"))

    accelerator_headroom_mib = (
        accelerator_capacity_mib - accelerator_used_mib if accelerator_capacity_mib is not None else None
    )
    ram_headroom_mib = ram_capacity_mib - host_used_mib if ram_capacity_mib is not None else None

    # The headroom target is per GPU: every card in a split must keep its own.
    accelerator_status = _status_from_headroom(accelerator_headroom_mib, accelerator_capacity_mib, target_mib * gpu_count)
    ram_status = _status_from_headroom(ram_headroom_mib, ram_capacity_mib, max(2048.0, target_mib))
    relevant = [accelerator_status]
    if host_used_mib > 512 or not kv_offload or layer_fraction < 1.0:
        relevant.append(ram_status)
    status = _worst_status(relevant)

    accelerator_name = _accelerator_label(pool["gpus"]) or ("Unified memory" if unified_memory else "Accelerator")
    warnings: list[str] = []
    if not model:
        warnings.append("No matched model was available; fit estimate uses generic model assumptions.")
    if not accelerator_capacity_mib and layer_fraction > 0:
        warnings.append("Accelerator memory capacity is unknown, so the fit badge is approximate.")
    if host_used_mib > 512 and ram_capacity_mib is None:
        warnings.append("Host RAM capacity is unknown, so CPU/offload pressure is not fully checked.")
    if n_ctx_train and ctx > n_ctx_train:
        warnings.append(
            f"Context {int(ctx)} exceeds the model's trained context ({n_ctx_train}); "
            "output quality usually degrades past it unless RoPE/YaRN scaling is configured."
        )

    return {
        "status": status,
        "label": _status_label(status),
        "accelerator_status": accelerator_status,
        "ram_status": ram_status,
        "accelerator_name": accelerator_name,
        "accelerator_count": gpu_count if layer_fraction > 0 else 0,
        "backend": primary_gpu.get("acceleration_backend") or primary_gpu.get("backend"),
        "uses_ram_offload": host_used_mib > 512 or not kv_offload or layer_fraction < 1.0,
        "model_size_mib": _round_mib(model_size_mib) or None,
        "estimated": {
            "accelerator_used_mib": _round_mib(accelerator_used_mib),
            "accelerator_capacity_mib": _round_mib(accelerator_capacity_mib),
            "accelerator_headroom_mib": _round_mib(accelerator_headroom_mib),
            "ram_used_mib": _round_mib(host_used_mib),
            "ram_capacity_mib": _round_mib(ram_capacity_mib),
            "ram_headroom_mib": _round_mib(ram_headroom_mib),
            "kv_cache_mib": _round_mib(kv_cache_mib),
            "compute_mib": _round_mib(compute_mib),
            "target_headroom_mib": _round_mib(target_mib),
        },
        "inputs": {
            "ctx_size": int(ctx),
            "n_ctx_train": n_ctx_train,
            "gpu_layer_fraction": round(layer_fraction, 2),
            "cache_type_k": params.get("cache_type_k"),
            "cache_type_v": params.get("cache_type_v"),
            "kv_offload": kv_offload,
            "op_offload": op_offload,
        },
        "warnings": warnings,
    }


def enrich_profiles_with_fit_status(
    profiles: list[dict[str, Any]],
    hardware: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for profile in profiles:
        item = dict(profile)
        item["fit_status"] = estimate_memory_fit(item.get("params") or {}, item.get("model"), hardware)
        enriched.append(item)
    return enriched


def estimate_tokens_per_second(
    params: dict[str, Any],
    model: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a decode-speed estimate calibrated with hardware bandwidth data."""

    hardware = hardware or {}
    model_params_b = _model_params_b(model) or 13.0
    primary_gpu = hardware.get("primary_gpu") or {}
    gpu_name = str(primary_gpu.get("name") or "")
    logical_cores = (hardware.get("cpu") or {}).get("logical_cores") or 8
    backend = str(primary_gpu.get("acceleration_backend") or primary_gpu.get("backend") or "")
    selected_backend = str(params.get("acceleration_backend") or "").lower()
    gpu_factor = _gpu_factor(gpu_name)
    if "metal" in backend.lower() or selected_backend == "metal":
        gpu_factor = max(gpu_factor, 0.64)
    elif selected_backend in {"vulkan", "hip", "rocm"}:
        gpu_factor = max(gpu_factor, 0.38)
    elif selected_backend == "sycl":
        gpu_factor = max(gpu_factor, 0.3)
    elif selected_backend == "cpu":
        gpu_factor = 0.0
    quant_factor = _quant_factor(model, params)
    layer_fraction = 0.0 if selected_backend == "cpu" else _layer_fraction(params, model)

    gpu_bandwidth_gbps = primary_gpu.get("vram_bandwidth_gbps")
    ram_bandwidth_gbps = (hardware.get("memory") or {}).get("ram_bandwidth_gbps")
    has_bandwidth_info = gpu_bandwidth_gbps is not None or ram_bandwidth_gbps is not None

    gpu_decode = 1140 * gpu_factor * quant_factor / math.sqrt(max(model_params_b, 0.5))
    cpu_decode = max(1.2, 9.0 * math.sqrt(max(float(logical_cores), 1.0)) / math.sqrt(max(model_params_b, 1.0)))
    blended = gpu_decode * (layer_fraction**1.35) + cpu_decode * (1.0 - layer_fraction)

    ctx = _float_or_none(params.get("ctx_size"))
    if ctx == 0:
        ctx = model_context_length(model)
    ctx = ctx or 4096
    ctx_factor = max(0.72, 1.0 - min(ctx, 262144) / 262144 * 0.18)
    batch = _float_or_none(params.get("batch_size")) or 512
    ubatch = _float_or_none(params.get("ubatch_size")) or 512
    # Tuning that speeds up the compute side only. It goes in before the bandwidth
    # cap, because no setting makes the weights stream faster.
    blended *= 1.0 + min(max(batch, 1), 2048) / 2048 * 0.05
    if params.get("flash_attn", True) and ctx >= 8192:
        blended *= 1.06
    batch_factor = 1.0
    if ubatch < 256:
        batch_factor *= 0.92
    if not params.get("kv_offload", True) and layer_fraction > 0.5:
        batch_factor *= 0.74
    if not params.get("op_offload", True) and layer_fraction > 0.25:
        batch_factor *= 0.9
    if params.get("draft_model") and str(params.get("spec_type", "")).strip():
        batch_factor *= 1.08

    # Memory bandwidth is a hard ceiling on decode speed: a token cannot be
    # produced faster than the weights it reads can be streamed. Apply it as a
    # cap (min), never a boost, and only trust "high" confidence when the cap
    # actually binds — having the numbers present is not the same as using them.
    bandwidth_bound = False
    calibrated = True
    model_gb = (_model_size_mib(model) or _model_size_mib({"params_b": model_params_b}) or 0.0) * 1024 * 1024 / 1e9
    if layer_fraction >= 1.0 and gpu_bandwidth_gbps and gpu_bandwidth_gbps > 0:
        ceiling = _estimate_gpu_speed(gpu_bandwidth_gbps, model_gb)
        if ceiling > 0 and ceiling < blended:
            blended = ceiling
            bandwidth_bound = True
            # The calibration runs were GDDR cards with models of 2 GB and up. HBM
            # cards (buses wider than 512 bits) reach a smaller share of their peak.
            calibrated = model_gb >= 2 and (primary_gpu.get("vram_bus_width_bits") or 0) <= 512
    if layer_fraction < 1.0 and ram_bandwidth_gbps and ram_bandwidth_gbps > 0:
        ceiling = _estimate_ram_spill_speed(ram_bandwidth_gbps, model_params_b, layer_fraction)
        if ceiling > 0 and ceiling < blended:
            blended = ceiling
            bandwidth_bound = True

    estimate = max(0.5, blended * ctx_factor * batch_factor)
    if bandwidth_bound and calibrated and model:
        confidence = "high"
    elif model and primary_gpu:
        confidence = "medium"
    else:
        confidence = "low"
    low = estimate * (0.82 if confidence == "high" else 0.72 if confidence == "medium" else 0.55)
    high = estimate * (1.18 if confidence == "high" else 1.28 if confidence == "medium" else 1.55)

    assumptions = [
        "Estimate is for decode speed after the prompt is processed.",
        "Real speed depends on the exact llama.cpp build, prompt shape, and background load.",
    ]
    if has_bandwidth_info:
        if gpu_bandwidth_gbps:
            assumptions.append(f"GPU VRAM bandwidth detected: {gpu_bandwidth_gbps} GB/s.")
        if ram_bandwidth_gbps:
            assumptions.append(f"System RAM bandwidth detected: {ram_bandwidth_gbps} GB/s.")
    if bandwidth_bound:
        assumptions.append("Estimate is capped by measured memory bandwidth (decode is bandwidth-bound).")
    if layer_fraction < 1:
        assumptions.append("Partial GPU layers usually means more system RAM traffic and lower speed.")
    if not params.get("kv_offload", True):
        assumptions.append("KV cache offload is disabled, so long contexts may run slower.")

    return {
        "estimate_tps": round(estimate, 1),
        "low_tps": round(low, 1),
        "high_tps": round(high, 1),
        "confidence": confidence,
        "model_params_b": round(model_params_b, 2),
        "gpu_name": gpu_name or None,
        "gpu_layer_fraction": round(layer_fraction, 2),
        "assumptions": assumptions,
    }


# Fitted to 21 published toolcall-bench runs (llama.cpp v1.0.0) of dense models held
# entirely in VRAM on an RTX 3060 Ti and an RTX 4070 Ti. Either card's fit predicts
# the other's models of 2 GB and up to within about 15%.
_GPU_BANDWIDTH_EFFICIENCY = 0.92
_GPU_TOKEN_OVERHEAD_S = 0.002


def _estimate_gpu_speed(gpu_bandwidth_gbps: float, model_gb: float) -> float:
    """Decode tokens/s for a model fully in VRAM: stream the weights, plus a fixed cost per token."""
    if gpu_bandwidth_gbps <= 0 or model_gb <= 0:
        return 0.0
    return 1.0 / (model_gb / (gpu_bandwidth_gbps * _GPU_BANDWIDTH_EFFICIENCY) + _GPU_TOKEN_OVERHEAD_S)


def _estimate_ram_spill_speed(ram_bandwidth_gbps: float, model_params_b: float, layer_fraction: float) -> float:
    """RAM-bandwidth ceiling on TPS when part of the model spills to system RAM.

    ram_bandwidth_gbps is GB/s (bytes). Each token must stream the spilled
    fraction of the weights through host RAM (the slow path that dominates),
    so tps_ceiling = (RAM bytes/s) / (spilled model bytes per token). Weight
    size assumes ~4.8 bits/param (Q4-class), as in _model_size_mib.
    """
    if ram_bandwidth_gbps <= 0 or model_params_b <= 0:
        return 0.0
    spill_fraction = max(1.0 - layer_fraction, 0.0)
    if spill_fraction <= 0:
        return 0.0
    spilled_bytes_per_token = model_params_b * 1e9 * 4.8 / 8 * spill_fraction
    ram_bytes_per_s = ram_bandwidth_gbps * 1e9
    return max(ram_bytes_per_s / spilled_bytes_per_token, 0.3)
