from __future__ import annotations

import hashlib
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import AppConfig
from .estimates import recommend_jinja
from .inventory import build_inventory
from .manifest import load_profiles
from .mlc_llm_args import is_hf_model
from .models import discover_models
from .paths import find_project_root
from .schema import ModelFile, ModelProfile


# Configuration for tokenization
DEFAULT_STOPWORDS = {
    "a", "agent", "and", "coder", "gguf", "instruct", "it", "large", 
    "mode", "no", "on", "reasoning", "server", "the"
}

@dataclass
class ResolvedProfile:
    mode: str
    name: str
    description: str
    profile: dict[str, Any]
    model: dict[str, Any] | None
    launchable: bool
    confidence: float
    warnings: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    # True for a model file no profile covers, offered with default settings.
    auto: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokens(value: str, stopwords: set[str] = DEFAULT_STOPWORDS) -> set[str]:
    normalized = re.sub(r"(?i)(qwen)3[._-]?6", r"\g<1>36", value)
    normalized = re.sub(r"(?i)(qwen)3[._-]?5", r"\g<1>35", normalized)
    raw = re.findall(r"[a-zA-Z0-9]+", normalized.lower())
    tokens: set[str] = set()
    for token in raw:
        if token in stopwords or len(token) < 2:
            continue
        tokens.add(token)
        split = re.match(r"([a-z]+)(\d+)(b)?$", token)
        if split:
            tokens.add(split.group(1))
            tokens.add(split.group(2) + (split.group(3) or ""))
        quant_split = re.match(r"q(\d+)([a-z]+)?$", token)
        if quant_split:
            tokens.add(f"q{quant_split.group(1)}")
    return tokens


def _profile_text(profile: ModelProfile) -> str:
    parts = [profile.mode, profile.name, profile.description, profile.script or ""]
    params = profile.recommended_params
    for key in ["alias"]:
        value = params.get(key)
        if isinstance(value, str):
            parts.append(value)
    return " ".join(parts)


def _model_text(model: ModelFile) -> str:
    parts = [model.name, model.path, model.quant or ""]
    if model.params_b:
        if float(model.params_b).is_integer():
            parts.append(f"{int(model.params_b)}b")
        else:
            parts.append(f"{model.params_b}b")
    return " ".join(parts)


def _score(profile: ModelProfile, model: ModelFile) -> float:
    profile_tokens = _tokens(_profile_text(profile))
    model_tokens = _tokens(_model_text(model))
    if not profile_tokens or not model_tokens:
        return 0.0
    overlap = profile_tokens & model_tokens
    score = len(overlap) / max(3, len(profile_tokens))

    profile_params = profile.model_size_gb
    if profile_params and model.size_bytes:
        model_gb = model.size_bytes / (1024**3)
        if abs(float(profile_params) - model_gb) <= max(1.0, float(profile_params) * 0.1):
            score += 0.15

    if profile.mode.lower() in model.path.lower():
        score += 0.15
    return min(score, 1.0)


def _path_model(profile: ModelProfile, models: list[ModelFile]) -> ModelFile | None:
    if not profile.model_path:
        return None
    try:
        profile_path = Path(profile.model_path).expanduser().resolve()
    except OSError:
        return None
    for model in models:
        try:
            if Path(model.path).expanduser().resolve() == profile_path:
                return model
        except OSError:
            continue
    return None


def _best_model(profile: ModelProfile, models: list[ModelFile]) -> tuple[ModelFile | None, float, list[str]]:
    by_path = _path_model(profile, models)
    if by_path:
        return by_path, 1.0, []
    scored = sorted(((_score(profile, model), model) for model in models), key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < 0.25:
        return None, 0.0, []
    warnings: list[str] = []
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08:
        warnings.append(
            f"Model match is ambiguous: also considered '{scored[1][1].name}' with score {scored[1][0]:.2f}."
        )
    return scored[0][1], scored[0][0], warnings


def _runtime(params: dict[str, Any]) -> str:
    return str(params.get("runtime") or "").strip() or "llama.cpp"


def _mlc_model(params: dict[str, Any]) -> tuple[ModelFile | None, float, list[str]]:
    """An MLC LLM profile's model: an MLC weight folder or an HF:// id, never a GGUF match."""

    raw = str(params.get("mlc_model") or "").strip()
    if not raw:
        return None, 0.0, ["MLC LLM profiles name their model with mlc_model: an MLC weight folder or an HF:// id."]
    if is_hf_model(raw):
        name = raw.split("://", 1)[1].rstrip("/").split("/")[-1] or raw
        # mlc_llm serve downloads it into its own cache on first start.
        return _mlc_model_file(raw, name, "huggingface"), 1.0, []
    folder = Path(raw).expanduser()
    if not (folder / "mlc-chat-config.json").is_file():
        return None, 0.0, [f"mlc_model is not an MLC weight folder (no mlc-chat-config.json): {raw}"]
    return _mlc_model_file(str(folder), folder.name, "local"), 1.0, []


def _mlc_model_file(path: str, name: str, source: str) -> ModelFile:
    return ModelFile(
        id=hashlib.sha1(path.encode("utf-8")).hexdigest()[:16],
        name=name,
        path=path,
        source=source,
        format="mlc",
        size_bytes=0,
    )


def _resolved_params(profile: ModelProfile) -> dict[str, Any]:
    params = dict(profile.recommended_params)
    description = profile.description.lower()
    mode = profile.mode.lower()
    reasoning_disabled = any(token in description for token in ["no reasoning", "reasoning off", "non-reasoning"])
    reasoning_enabled = any(token in description for token in ["reasoning on", "reasoning mode"])
    wants_reasoning = not reasoning_disabled and (reasoning_enabled or mode.endswith("think") or "-think" in mode)
    params.setdefault("host", "127.0.0.1")
    params.setdefault("port", 8080)
    params.setdefault("alias", profile.mode or "local-model")
    if _runtime(params) == "koboldcpp":
        # A llama.cpp fork on the same GGUF files, but it picks its own backend,
        # threads, GPU layers (autofit) and batch size when left unset, so only
        # the settings whose defaults InferenceDeck chooses deliberately are set.
        params.setdefault("reasoning", wants_reasoning)
        if "threads" in params:
            params.setdefault("threads_batch", params["threads"])
        if "jinja" not in params and profile.model_path:
            params.setdefault("jinja", recommend_jinja(profile.model_path, probe=False)["recommended"])
        return params
    if _runtime(params) != "llama.cpp":
        # vllm-server and mlc_llm serve take their own flags; none of the
        # llama-server defaults below apply. Reasoning is only forced when the profile says so, because
        # leaving it unset lets the chat template pick its own default.
        if wants_reasoning or reasoning_disabled:
            params.setdefault("reasoning", wants_reasoning)
        return params
    params.setdefault("reasoning", wants_reasoning)
    params.setdefault("threads_batch", params.get("threads", 4))
    params.setdefault("batch_size", 512)
    params.setdefault("ubatch_size", min(int(params.get("batch_size", 512)), 512))
    params.setdefault("flash_attn", True)
    params.setdefault("kv_offload", True)
    params.setdefault("op_offload", True)
    # Detection-driven jinja default: on when the model's chat template advertises
    # tool calling (needed so tool-capable models don't loop tool calls). Cache-only
    # (probe=False) so resolving the profiles list never blocks on a GGUF read; an
    # explicit saved value always wins via setdefault.
    if "jinja" not in params and profile.model_path:
        params.setdefault("jinja", recommend_jinja(profile.model_path, probe=False)["recommended"])
    params.setdefault("acceleration_backend", "auto")
    params.setdefault("device", "auto")
    return params


def _validate_resolved(profile: ModelProfile, model: ModelFile | None, params: dict[str, Any], confidence: float) -> tuple[bool, list[str], list[str]]:
    warnings = list(profile.portable_warnings)
    missing: list[str] = []
    if not model:
        missing.append("model")
    if confidence < CONFIDENT_MATCH and model:
        warnings.append(f"Low-confidence model match ({confidence:.2f}); confirm before launching.")

    text = " ".join([profile.mode, profile.name, profile.description]).lower()
    # vllm.cpp runs MTP from the checkpoint's own heads via speculative_config,
    # not from a separate draft GGUF.
    # KoboldCpp, like llama.cpp, drafts from a separate GGUF.
    if "mtp" in text and _runtime(params) in ("llama.cpp", "koboldcpp"):
        draft_model = str(params.get("draft_model", "")).strip()
        if not draft_model:
            missing.append("draft_model")
        elif not Path(draft_model).expanduser().exists():
            missing.append("draft_model")
            warnings.append(f"Draft model does not exist: {draft_model}")
        if model and "mtp" not in model.path.lower() and "gemma" not in text:
            warnings.append("MTP profile matched a non-MTP model path; this may require a WSL or custom backend.")

    runtime = _runtime(params)
    if runtime == "vllm.cpp":
        # vllm.cpp sizes its KV pool from ctx_size; the rest are llama.cpp knobs.
        required = ["ctx_size"]
    elif runtime in ("mlc-llm", "koboldcpp"):
        # MLC reads the context window from mlc-chat-config.json; KoboldCpp
        # defaults the context and autofits GPU layers itself.
        required = []
    else:
        required = ["ctx_size", "threads", "cache_type_k", "cache_type_v", "gpu_layers"]
    for key in required:
        if key not in params:
            missing.append(f"param:{key}")

    return not missing, warnings, missing


# Below this a profile's model match is only a guess (see _validate_resolved).
CONFIDENT_MATCH = 0.45
# Smaller GGUFs are vocab files, adapters and the like, not models to chat with.
MIN_AUTO_MODEL_BYTES = 100 * 1024 * 1024
AUTO_CTX_SIZE = 8192


def _auto_modes(models: list[ModelFile], taken: set[str]) -> dict[str, str]:
    """Model path -> profile mode: the file name, plus the model id where that isn't unique."""
    slugs = {m.path: re.sub(r"[^A-Za-z0-9._-]+", "-", Path(m.path).stem).strip("-.") or "model" for m in models}
    counts: dict[str, int] = {}
    for slug in slugs.values():
        counts[slug.lower()] = counts.get(slug.lower(), 0) + 1
    return {
        m.path: slugs[m.path]
        if counts[slugs[m.path].lower()] == 1 and slugs[m.path].lower() not in taken
        else f"{slugs[m.path]}-{m.id[:8]}"
        for m in models
    }


def auto_profiles(models: list[ModelFile], resolved: list[ResolvedProfile]) -> list[ResolvedProfile]:
    """A startable profile for each model file that no profile runs, so any downloaded model can be picked."""
    covered = {p.model["path"] for p in resolved if p.model and p.launchable and p.confidence >= CONFIDENT_MATCH}
    # MTP files are draft models for another model; they can't run on their own.
    wanted = [m for m in models if m.format == "GGUF" and m.path not in covered
              and m.size_bytes >= MIN_AUTO_MODEL_BYTES and "mtp" not in Path(m.path).name.lower()]
    if not wanted:
        return []
    config = AppConfig.load()
    modes = _auto_modes(wanted, {p.mode.lower() for p in resolved})
    result = []
    for model in wanted:
        profile = ModelProfile(
            mode=modes[model.path], name=Path(model.path).stem, description="", script=None, script_path=None,
            script_exists=False, model_path=model.path, model_exists=True,
            recommended_params={
                "host": config.default_host, "port": config.default_port, "ctx_size": AUTO_CTX_SIZE,
                "threads": max(1, (os.cpu_count() or 4) // 2), "gpu_layers": 999,
                "cache_type_k": "f16", "cache_type_v": "f16",
            },
        )
        incomplete = bool(model.split_total and model.warnings)
        result.append(ResolvedProfile(
            mode=profile.mode, name=profile.name, description=profile.description, profile=profile.to_dict(),
            model=model.to_dict(), launchable=not incomplete, confidence=1.0, warnings=list(model.warnings),
            missing=["model parts"] if incomplete else [], params=_resolved_params(profile), auto=True,
        ))
    return result


def resolve_profiles(
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    *,
    include_auto: bool = False,
) -> list[ResolvedProfile]:
    """Profiles from models.json matched to local models; ``include_auto`` adds the models none of them runs."""
    root = Path(project_root).expanduser().resolve() if project_root else find_project_root()
    model_paths = [Path(path).expanduser() for path in model_dirs] if model_dirs else None
    profiles = load_profiles(root)
    models = discover_models(model_paths, root)
    resolved: list[ResolvedProfile] = []
    for profile in profiles:
        params = _resolved_params(profile)
        if _runtime(params) == "mlc-llm":
            model, confidence, match_warnings = _mlc_model(params)
        else:
            model, confidence, match_warnings = _best_model(profile, models)
        launchable, warnings, missing = _validate_resolved(profile, model, params, confidence)
        warnings = match_warnings + warnings
        resolved.append(
            ResolvedProfile(
                mode=profile.mode,
                name=profile.name,
                description=profile.description,
                profile=profile.to_dict(),
                model=model.to_dict() if model else None,
                launchable=launchable,
                confidence=round(confidence, 3),
                warnings=warnings,
                missing=missing,
                params=params,
            )
        )
    return resolved + auto_profiles(models, resolved) if include_auto else resolved


def resolved_inventory(
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
) -> dict[str, Any]:
    payload = build_inventory(project_root=project_root, model_dirs=model_dirs)
    payload["resolved_profiles"] = [profile.to_dict() for profile in resolve_profiles(project_root, model_dirs)]
    payload["summary"]["launchable_profile_count"] = len(
        [profile for profile in payload["resolved_profiles"] if profile["launchable"]]
    )
    return payload
