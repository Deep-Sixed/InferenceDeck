"""Benchmark a model on a Colab GPU, through RunnerPool's standalone jobs.

For models this machine's GPU can't hold. RunnerPool (``runnerpoold job run``) requests the
GPU, limits its time and releases it; the Google credential stays with it. InferenceDeck sends
itself as the job's script, so the benchmark there is the one that runs here
(``colab_bench.py``), and adds the result to the usual benchmark history.
"""

from __future__ import annotations

import base64
import io
import json
import statistics
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .benchmark import save_benchmark_result
from .colab_bench import RESULT_PREFIX
from .config import AppConfig
from .estimates import estimate_memory_fit
from .hf_download import resolve_download
from .proc import NO_WINDOW

# Smallest memory Colab gives under each name; a GPU not listed is not checked.
GPU_MEMORY_MIB = {"T4": 15360, "L4": 23034, "A100": 40960}

_BOOTSTRAP = """\
import base64, io, json, sys, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode({package!r}))).extractall("/content/inferencedeck-src")
sys.path.insert(0, "/content/inferencedeck-src")
from inferencedeck.colab_bench import main
sys.exit(main(json.loads({spec!r})))
"""


def job_script(spec: dict[str, Any]) -> str:
    """A script that unpacks this InferenceDeck and runs ``colab_bench.main(spec)``."""
    root = Path(__file__).resolve().parent
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*.py")):
            archive.write(path, Path(root.name) / path.relative_to(root))
    return _BOOTSTRAP.format(package=base64.b64encode(buffer.getvalue()).decode("ascii"), spec=json.dumps(spec))


def check_fit(size_bytes: int, gpu: str, ctx_size: int) -> str | None:
    """Why the model won't fit on ``gpu``, or None if it should or can't be told."""
    capacity = GPU_MEMORY_MIB.get(gpu)
    if not capacity or not size_bytes:
        return None
    card = {"name": gpu, "acceleration_backend": "cuda", "vram_total_bytes": capacity * 1024 * 1024}
    params = {"ctx_size": ctx_size, "gpu_layers": 99, "cache_type_k": "f16", "cache_type_v": "f16"}
    fit = estimate_memory_fit(params, {"size_bytes": size_bytes}, {"primary_gpu": card, "gpus": [card]})["estimated"]
    used = fit["accelerator_used_mib"]
    if used is None or used <= capacity:
        return None
    return f"needs about {used / 1024:.0f} GiB with a {ctx_size}-token context, and Colab's {gpu} has {capacity / 1024:.0f} GiB"


def _run_job(argv: list[str], script: str) -> tuple[int, dict[str, Any] | None, bool]:
    """Run the job, showing its progress on stderr: exit code, result, whether Ctrl-C was pressed."""
    result, interrupted = None, False
    process = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW.get("creationflags", 0),  # CREATE_NO_WINDOW on Windows
    )
    try:
        process.stdin.write(script)
        process.stdin.close()
    except OSError:
        pass  # it exited already; its exit code and stderr say why
    while True:
        try:
            for line in process.stdout:
                if line.startswith(RESULT_PREFIX):
                    result = json.loads(line[len(RESULT_PREFIX):])
                else:
                    sys.stderr.write(line)
            return process.wait(), result, interrupted
        except KeyboardInterrupt:
            if interrupted:
                raise
            # The command got it too, so RunnerPool is releasing the GPU: stay to show how that goes.
            interrupted = True


def _history_entry(name: str, gpu: str, result: dict[str, Any]) -> dict[str, Any]:
    short = [run for run in result["runs"] if run["label"] == "short"]
    long = next(run for run in result["runs"] if run["label"] == "long")
    speed = statistics.median_low(run["tokens_per_second"] for run in short)
    typical = next(run for run in short if run["tokens_per_second"] == speed)
    return {
        **{key: value for key, value in typical.items() if key != "label"},
        # The short prompt is mostly cached after its first run, so its prompt speed means little.
        "prompt_tokens_per_second": long["prompt_tokens_per_second"],
        "mode": f"{name} (Colab {gpu})",
        "location": "colab",
        "created_at": datetime.now(timezone.utc).isoformat(),
        **{key: result.get(key) for key in ("model", "ctx_size", "gpu", "estimate", "runs", "seconds")},
    }


def run_colab_benchmark(
    repo_id: str,
    quant: str | None = None,
    pattern: str | None = None,
    revision: str = "main",
    gpu: str = "T4",
    high_mem: bool = False,
    ctx_size: int = 8192,
    max_minutes: int = 20,
    force: bool = False,
) -> dict[str, Any]:
    """Benchmark one GGUF from a public Hugging Face repo on a Colab GPU. Uses compute units."""
    command = AppConfig.load().runnerpool_command
    if not command:
        return {"success": False, "error": "Set runnerpool_command in config.json to the command that runs runnerpoold, "
                                           "for example [\"sudo\", \"-n\", \"runnerpoold\"]."}
    # Everything that can be checked without a GPU is, before paying for one.
    plan = resolve_download(repo_id, pattern=pattern, quant=quant, include_mmproj=False, revision=revision)
    if not plan.get("success"):
        return plan
    gpu = gpu.upper()
    problem = check_fit(plan["total_bytes"], gpu, ctx_size)
    if problem and not force:
        return {"success": False, "error": f"{plan['variant']['name']} {problem}. Use a larger GPU, or --force."}

    spec = {"repo_id": repo_id, "quant": quant, "pattern": pattern, "revision": revision, "ctx_size": ctx_size}
    argv = [*command, "job", "run", "--gpu", gpu, "--max-minutes", str(max_minutes), *(["--high-mem"] if high_mem else []), "-"]
    try:
        code, result, interrupted = _run_job(argv, job_script(spec))
    except OSError as exc:
        return {"success": False, "error": f"Could not run {command[0]}: {exc}"}
    if interrupted:
        # A wsl.exe or ssh in between can exit before RunnerPool has finished releasing.
        return {"success": False, "exit_code": code,
                "error": "Interrupted. RunnerPool releases the GPU within seconds; `runnerpoold job list` shows any job still running."}
    if not result or result.get("error"):
        reason = (result or {}).get("error") or "The job ended without a result; its messages are above."
        return {"success": False, "error": reason, "exit_code": code, "result": result}
    benchmark = _history_entry(Path(plan["variant"]["name"]).name.removesuffix(".gguf"), gpu, result)
    save_benchmark_result(benchmark)
    outcome = {"success": code == 0, "benchmark": benchmark}
    if code:
        # The measurement is good, but RunnerPool may not have confirmed the release.
        outcome["error"] = f"The benchmark finished, but the job exited with {code}: check that its GPU was released."
    return outcome
