from __future__ import annotations

import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from inferencedeck import benchmark, colab, telemetry
from inferencedeck.colab_bench import RESULT_PREFIX
from inferencedeck.config import AppConfig

GIB = 1024**3


def _run(label: str, speed: float, prompt_speed: float) -> dict:
    return {"label": label, "tokens_per_second": speed, "prompt_tokens_per_second": prompt_speed, "completion_tokens": 256,
            "prompt_tokens": 56, "elapsed_seconds": 6.2, "timing_source": "server"}


RESULT = {
    "model": "Qwen3-32B-Q4_K_M.gguf", "ctx_size": 8192, "gpu": {"name": "Tesla T4"}, "seconds": {"total": 90},
    "runs": [_run("short", 41.2, 451.0), _run("short", 41.4, 34.5), _run("short", 41.3, 34.6), _run("long", 39.5, 1209.0)],
}

# Stands in for runnerpoold: records what it was sent, then behaves as told.
FAKE = """\
import json, sys
json.dump({"argv": sys.argv[2:], "script": sys.stdin.read()}, open(sys.argv[1] + "/seen.json", "w"))
print("some script output é")
sys.stderr.write("job: released\\n")
plan = json.load(open(sys.argv[1] + "/plan.json"))
if plan["line"]:
    print(plan["line"])
sys.exit(plan["code"])
"""


class ColabBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        (self.dir / "fake.py").write_text(FAKE, encoding="utf-8")
        env = {"LCC_CONFIG_DIR": str(self.dir / "config"), "LCC_CACHE_DIR": str(self.dir / "cache"), "PYTHONIOENCODING": "utf-8"}
        for patch in (
            mock.patch.dict(os.environ, env),
            mock.patch("inferencedeck.hf_download.list_repo_files", return_value=[{"path": "Qwen3-32B-Q4_K_M.gguf", "size": 10 * GIB}]),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        AppConfig(runnerpool_command=[sys.executable, str(self.dir / "fake.py"), str(self.dir)]).save()

    def go(self, result: dict | None = RESULT, code: int = 0, **options) -> dict:
        line = RESULT_PREFIX + json.dumps(result) if result else ""
        (self.dir / "plan.json").write_text(json.dumps({"line": line, "code": code}), encoding="utf-8")
        with mock.patch("sys.stderr", io.StringIO()):
            return colab.run_colab_benchmark("Qwen/Qwen3-32B-GGUF", quant="Q4_K_M", **options)

    def test_runs_the_job_and_records_the_result(self) -> None:
        outcome = self.go(gpu="t4", max_minutes=7, high_mem=True)
        self.assertTrue(outcome["success"], outcome)
        seen = json.loads((self.dir / "seen.json").read_text())
        self.assertEqual(seen["argv"], ["job", "run", "--gpu", "T4", "--max-minutes", "7", "--high-mem", "-"])

        [entry] = benchmark.load_benchmark_results()
        self.assertEqual(entry["mode"], "Qwen3-32B-Q4_K_M (Colab T4)")
        # The middle short run; the prompt speed is the long prompt's, which isn't cached.
        self.assertEqual((entry["tokens_per_second"], entry["prompt_tokens_per_second"]), (41.3, 1209.0))
        self.assertEqual(telemetry.latest_benchmarks(), [], "a Colab speed is not this machine's")

    def test_the_script_carries_this_package_and_no_secrets(self) -> None:
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret"}):
            self.go()
        script = json.loads((self.dir / "seen.json").read_text())["script"]
        compile(script, "job", "exec")
        self.assertNotIn("hf_secret", script)
        package = base64.b64decode(re.search(r"b64decode\('([^']+)'\)", script).group(1))
        names = zipfile.ZipFile(io.BytesIO(package)).namelist()
        self.assertIn("inferencedeck/colab_bench.py", names)
        self.assertTrue(all(name.endswith(".py") for name in names))
        self.assertLess(len(script), 4 << 20, "RunnerPool's limit for a script")

    def test_failures_are_reported_and_not_recorded(self) -> None:
        for result, code, expected in (
            (None, 1, "without a result"),
            ({**RESULT, "error": "RuntimeError: no space"}, 1, "no space"),
        ):
            outcome = self.go(result, code)
            self.assertFalse(outcome["success"])
            self.assertIn(expected, outcome["error"])
        self.assertEqual(benchmark.load_benchmark_results(), [])

    def test_an_unconfirmed_release_is_an_error_but_keeps_the_measurement(self) -> None:
        outcome = self.go(code=1)
        self.assertFalse(outcome["success"])
        self.assertIn("released", outcome["error"])
        self.assertEqual(len(benchmark.load_benchmark_results()), 1)

    def test_nothing_is_started_for_a_request_that_cannot_work(self) -> None:
        with mock.patch.object(colab, "_run_job") as job:
            self.assertIn("No GGUF", colab.run_colab_benchmark("Qwen/Qwen3-32B-GGUF", quant="Q8_0")["error"])
            self.assertIn("Colab's T4 has 15 GiB", self.go(ctx_size=131072)["error"])
            AppConfig().save()
            self.assertIn("runnerpool_command", self.go()["error"])
            job.assert_not_called()

    def test_a_missing_runnerpool_is_explained(self) -> None:
        AppConfig(runnerpool_command=[str(self.dir / "absent")]).save()
        self.assertIn("Could not run", self.go()["error"])

    @unittest.skipIf(os.name == "nt", "sends a POSIX terminal's Ctrl-C")
    def test_ctrl_c_waits_for_the_release(self) -> None:
        (self.dir / "fake.py").write_text(
            "import sys, time\n"
            "sys.stdin.read()\n"
            "try:\n    print('ready', flush=True); time.sleep(30)\n"
            "except KeyboardInterrupt:\n    time.sleep(0.3); print('released', file=sys.stderr); sys.exit(130)\n", encoding="utf-8")
        command = "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler)\n" \
                  "from inferencedeck import colab; print(colab._run_job(sys.argv[1:], 'x'))"
        process = subprocess.Popen([sys.executable, "-c", command, sys.executable, str(self.dir / "fake.py")], text=True,
                                   cwd=Path(__file__).resolve().parent.parent, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(process.stderr.readline(), "ready\n")
        os.killpg(process.pid, signal.SIGINT)
        out, err = process.communicate(timeout=20)
        self.assertEqual((out.strip(), err.strip()), ("(130, None, True)", "released"))

    def test_fit(self) -> None:
        self.assertIsNone(colab.check_fit(4 * GIB, "T4", 8192))
        self.assertIsNotNone(colab.check_fit(18 * GIB, "T4", 8192))
        self.assertIsNone(colab.check_fit(18 * GIB, "A100", 8192))
        self.assertIsNone(colab.check_fit(18 * GIB, "V28", 8192), "unknown GPUs are not guessed at")


if __name__ == "__main__":
    unittest.main()
