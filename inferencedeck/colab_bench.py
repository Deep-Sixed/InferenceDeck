"""The half of ``colab.py`` that runs on the Colab machine.

Downloads the model, starts it with InferenceDeck's own launch code and times it. Progress goes
to stderr; the result is one line on stdout after RESULT_PREFIX.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .proc import run as run_hidden

RESULT_PREFIX = "INFERENCEDECK_RESULT "
WORK = Path("/content/deck")
# conda-forge ships llama.cpp built for CUDA, which llama.cpp's own Linux releases don't.
CONDA = "https://conda.anaconda.org/conda-forge/linux-64/"
MICROMAMBA = "micromamba-2.10.0-1.tar.bz2"
MICROMAMBA_SHA256 = "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad"
LLAMA_CPP = "llama.cpp=13636=cuda129*"
START = time.monotonic()


def log(message: str) -> None:
    print(f"[{time.monotonic() - START:6.1f}s] {message}", file=sys.stderr, flush=True)


def _run(*argv: Any) -> str:
    done = run_hidden([str(arg) for arg in argv], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{argv[0]} failed ({done.returncode}): {(done.stderr or done.stdout)[-1500:]}")
    return done.stdout


def _install_llama() -> Path:
    archive = WORK / MICROMAMBA
    urllib.request.urlretrieve(CONDA + MICROMAMBA, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MICROMAMBA_SHA256:
        raise RuntimeError("micromamba checksum mismatch")
    _run("tar", "-xjf", archive, "-C", WORK, "bin/micromamba")
    _run(WORK / "bin/micromamba", "create", "-y", "-q", "--no-rc", "-r", WORK / "mamba", "-p", WORK / "llama",
         "--override-channels", "-c", "conda-forge", LLAMA_CPP)
    return WORK / "llama/bin/llama-server"


def _gpu_state() -> dict[str, Any]:
    fields = "name,memory.total,memory.used,driver_version"
    row = _run("nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits").splitlines()[0]
    name, total, used, driver = (part.strip() for part in row.split(","))
    return {"name": name, "total_mib": int(total), "used_mib": int(used), "driver": driver}


def _benchmark(spec: dict[str, Any], result: dict[str, Any]) -> None:
    from . import benchmark, server_manager
    from .estimates import estimate_tokens_per_second
    from .hardware import detect_system_hardware
    from .hf_download import download_model

    def timed(step: str, work: Callable[[], Any]) -> Any:
        began = time.monotonic()
        value = work()
        result["seconds"][step] = round(time.monotonic() - began, 1)
        log(f"{step} done in {result['seconds'][step]} s")
        return value

    models = WORK / "models"
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        llama = pool.submit(timed, "install_llama_cpp", _install_llama)
        wanted = {key: spec[key] for key in ("quant", "pattern", "revision")}
        pull = pool.submit(timed, "download_model", lambda: download_model(
            spec["repo_id"], **wanted, include_mmproj=False, dest_dir=str(models)))
        server, pulled = llama.result(), pull.result()
    if not pulled.get("success"):
        raise RuntimeError(f"download failed: {pulled.get('error')}")

    os.environ["LLAMA_SERVER"] = str(server)
    params = {"ctx_size": spec["ctx_size"], "gpu_layers": 99, "port": 18080, "threads": max(1, (os.cpu_count() or 2) // 2),
              "cache_type_k": "f16", "cache_type_v": "f16"}
    # Profiles find their model by name, so this one is named after the file just downloaded.
    file = (models / pulled["files"][0]).resolve()
    mode = file.stem.lower()
    profile = {"mode": mode, "name": file.stem, "recommended_params": params}
    (WORK / "models.json").write_text(json.dumps({"models": [profile]}), encoding="utf-8")

    prepared = server_manager.prepare_launch_command(mode, WORK)
    if not prepared.get("success"):
        raise RuntimeError(f"could not prepare the launch: {prepared.get('error')}")
    if Path(prepared["profile"]["model"]["path"]).resolve() != file:
        raise RuntimeError(f"the profile resolved to {prepared['profile']['model']['path']}, not {file}")
    result["model"] = file.name
    result["estimate"] = estimate_tokens_per_second(prepared["params"], prepared["profile"]["model"], detect_system_hardware())
    started = timed("load_model", lambda: server_manager.start_profile(mode, WORK))
    if not started.get("success"):
        raise RuntimeError(f"llama-server did not start: {json.dumps(started, default=str)[-3000:]}")
    result["gpu"] = _gpu_state()

    filler = "The quick brown fox jumps over the lazy dog near the river bank. "
    long_prompt = "Summarise this text in one paragraph.\n" + filler * (spec["ctx_size"] // 28)
    for label, prompt, tokens in [("short", None, 256)] * 3 + [("long", long_prompt, 128)]:
        outcome = benchmark.run_profile_benchmark(mode, WORK, prompt=prompt, completion_tokens=tokens, overrides={"temperature": 0})
        if not outcome.get("success"):
            raise RuntimeError(f"{label} prompt failed: {outcome.get('error')}")
        kept = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens", "tokens_per_second",
                "prompt_tokens_per_second", "elapsed_seconds", "timing_source")
        result["runs"].append({"label": label, **{key: outcome["benchmark"].get(key) for key in kept}})
        log(f"{label} prompt: {outcome['benchmark']['tokens_per_second']} tok/s")
    server_manager.stop_server(mode=mode)


def _report_download(done: threading.Event) -> None:
    while not done.wait(15):
        size = sum(path.stat().st_size for path in (WORK / "models").rglob("*") if path.is_file())
        log(f"working; {size / 1e9:.1f} GB of model on disk")


def main(spec: dict[str, Any]) -> int:
    result: dict[str, Any] = {"ctx_size": spec["ctx_size"], "runs": [], "seconds": {}}
    done = threading.Event()
    try:
        result["gpu"] = _gpu_state()
        log(f"GPU: {result['gpu']['name']}")
        (WORK / "models").mkdir(parents=True, exist_ok=True)
        os.environ.update(LCC_CONFIG_DIR=str(WORK / "config"), LCC_CACHE_DIR=str(WORK / "cache"),
                          LCC_modeL_DIRS=str(WORK / "models"), HF_HOME=str(WORK / "hf"))
        _run(sys.executable, "-m", "pip", "install", "-q", "gguf", "huggingface_hub")
        threading.Thread(target=_report_download, args=(done,), daemon=True).start()
        _benchmark(spec, result)
    except Exception as exc:
        traceback.print_exc()
        result["error"] = f"{type(exc).__name__}: {exc}"
    done.set()
    result["seconds"]["total"] = round(time.monotonic() - START, 1)
    print(RESULT_PREFIX + json.dumps(result, default=str), flush=True)
    return 1 if "error" in result else 0
