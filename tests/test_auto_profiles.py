"""Models without a profile can be started, and Tailscale's state is reported."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inferencedeck import profile_resolver, tailscale
from inferencedeck.control import ControlPlane
from inferencedeck.profile_resolver import resolve_profiles
from inferencedeck.server_manager import prepare_launch_command


class AutoProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "models").mkdir()
        for patch in (mock.patch.dict(os.environ, {"LCC_CONFIG_DIR": str(self.root / "config")}),
                      mock.patch.object(profile_resolver, "MIN_AUTO_MODEL_BYTES", 10)):
            patch.start()
            self.addCleanup(patch.stop)
        self.write_profiles([])

    def write_profiles(self, models: list) -> None:
        (self.root / "models.json").write_text(json.dumps({"models": models}), encoding="utf-8")

    def model(self, name: str, size: int = 100) -> None:
        path = self.root / "models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)

    def resolve(self, **kwargs):
        return resolve_profiles(self.root, [self.root / "models"], **kwargs)

    def test_unprofiled_models_become_startable(self) -> None:
        self.model("gemma 4 E2B.gguf")
        self.model("tiny-vocab.gguf", size=5)
        self.model("gemma-mtp-draft.gguf")
        self.assertEqual(self.resolve(), [])  # only on request
        [profile] = self.resolve(include_auto=True)
        self.assertTrue(profile.launchable and profile.auto)
        self.assertEqual((profile.mode, profile.name), ("gemma-4-E2B", "gemma 4 E2B"))
        self.assertEqual(profile.params["ctx_size"], 8192)

    def test_configured_folders_are_listed_and_launchable_alongside_the_default_ones(self) -> None:
        (self.root / "config").mkdir()
        extra = self.root / "extra"
        extra.mkdir()
        (extra / "from-config.gguf").write_bytes(b"x" * 100)
        (self.root / "config" / "config.json").write_text(json.dumps({"model_dirs": [str(extra)]}), encoding="utf-8")
        self.model("from-project.gguf")
        listed = {p["mode"] for p in ControlPlane(project_root=self.root).profiles()}
        self.assertLessEqual({"from-config", "from-project"}, listed)
        for mode in ("from-config", "from-project"):
            error = prepare_launch_command(mode, self.root).get("error") or ""
            self.assertNotIn("Unknown profile", error)

    def test_a_model_a_profile_runs_is_not_listed_twice(self) -> None:
        self.model("Qwen3-8B-Q4_K_M.gguf")
        self.write_profiles([{"mode": "qwen3-8b", "name": "Qwen3 8B Q4_K_M", "recommended_params": {
            "ctx_size": 8192, "threads": 4, "cache_type_k": "f16", "cache_type_v": "f16", "gpu_layers": 99}}])
        self.assertEqual([p.mode for p in self.resolve(include_auto=True)], ["qwen3-8b"])

    def test_same_file_name_in_two_folders_gets_distinct_modes(self) -> None:
        self.model("a/model.gguf")
        self.model("b/model.gguf")
        modes = [p.mode for p in self.resolve(include_auto=True)]
        self.assertEqual(len(set(modes)), 2)
        self.assertEqual(modes, [p.mode for p in self.resolve(include_auto=True)])  # and stay the same


class TailscaleStatusTests(unittest.TestCase):
    def read(self, stdout: str, cli: str | None = "/usr/bin/tailscale") -> dict:
        done = subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")
        with mock.patch.object(tailscale, "find_cli", return_value=cli), \
             mock.patch.object(tailscale, "run_hidden", return_value=done):
            return tailscale.read_status()

    def test_states(self) -> None:
        up = self.read('{"BackendState": "Running", "TailscaleIPs": ["100.1.2.3"]}')
        self.assertEqual((up["connected"], up["address"]), (True, "100.1.2.3"))
        self.assertEqual(self.read('{"BackendState": "NeedsLogin"}')["state"], "signed_out")
        self.assertEqual(self.read('{"BackendState": "Stopped"}')["state"], "not_running")
        self.assertEqual(self.read("failed to connect")["state"], "not_running")
        self.assertEqual(self.read("", cli=None)["state"], "not_installed")

    def test_tailnet_urls(self) -> None:
        for url in ("http://100.93.0.1:8716", "https://thanatos.tail1.ts.net"):
            self.assertTrue(tailscale.is_tailnet_url(url), url)
        for url in ("http://10.0.0.151:1236", "http://localhost", "http://[bad"):
            self.assertFalse(tailscale.is_tailnet_url(url), url)


if __name__ == "__main__":
    unittest.main()
