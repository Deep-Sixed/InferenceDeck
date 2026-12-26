"""Regressions: stops during a load, interrupted restores, cut-off streams and odd input."""

from __future__ import annotations

import json
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from inferencedeck import remotes, runtime_updates, server_manager, smart_tune, webui
from inferencedeck.auth import AuthState
from inferencedeck.gateway import anthropic_api, ollama_api, openai_api
from inferencedeck.gateway.ir import GatewayError


class ServerStateTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, value in (("cache_dir", lambda: Path(tmp.name)), ("prepare_launch_command", self._prepare)):
            patcher = mock.patch.object(server_manager, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._stop_all)

    def _prepare(self, mode, *_a, **_k):
        return {"success": True, "runtime": "koboldcpp", "profile": {"mode": mode, "model": {"path": "/x.gguf"}},
                "params": {"host": "127.0.0.1", "port": 1}, "warnings": [],
                "command": {"argv": [sys.executable, "-c", "import time;time.sleep(60)"], "cwd": None}}

    def _stop_all(self) -> None:
        for server in server_manager.list_servers():
            if server["running"]:
                server_manager.stop_server(server_id=server["id"])

    def _start_then(self, action) -> tuple[dict, dict]:
        result: dict = {}
        thread = threading.Thread(target=lambda: result.update(server_manager.start_profile("m")))
        thread.start()
        deadline = time.time() + 10
        while not (server := server_manager._find_server(mode="m")) and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(action(server_id=server["id"])["success"])
        thread.join(timeout=20)
        return result, server_manager._find_server(server["id"])

    def test_release_while_loading_stays_restorable(self) -> None:
        with mock.patch.object(server_manager, "emit_event") as emit:
            result, record = self._start_then(server_manager.release_gpu)
        self.assertEqual((result["success"], result["reason"]), (False, "stopped"))
        self.assertEqual(record["status"], server_manager.PARKED)
        self.assertNotIn("server.start_failed", [call.args[0] for call in emit.call_args_list])

    def test_stop_while_loading_is_not_a_timeout(self) -> None:
        result, record = self._start_then(server_manager.stop_server)
        self.assertEqual((result["reason"], record["status"]), ("stopped", "stopped"))

    def _park(self, **extra) -> None:
        server_manager._upsert_server({"id": "p", "mode": "m", "status": server_manager.PARKED, "pid": None,
                                       "restart": {"mode": "m", "overrides": {}}, **extra})

    def test_restore_that_raises_can_be_retried(self) -> None:
        self._park()
        with mock.patch.object(server_manager, "start_profile", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                server_manager.restore_server("p")
        self.assertEqual(server_manager._find_server("p")["status"], server_manager.PARKED)

    def test_restore_abandoned_by_a_dead_process_is_recovered(self) -> None:
        gone = subprocess.Popen([sys.executable, "-c", ""])
        gone.wait()
        self._park(status=server_manager.RESTORING, restoring_by={"pid": gone.pid, "identity": "old"})
        self.assertEqual(server_manager._find_server("p")["status"], server_manager.PARKED)

    def test_abandoned_restore_is_dropped_when_its_server_came_up(self) -> None:
        proc = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        server_manager._upsert_server({"id": "new", "mode": "m", "status": "running", "pid": proc.pid})
        self._park(status=server_manager.RESTORING)
        self.assertEqual([s["id"] for s in server_manager.list_servers()], ["new"])

    def test_late_server_is_promoted_only_once_it_answers(self) -> None:
        proc = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        server_manager._upsert_server({"id": "s", "mode": "m", "status": "startup_timeout", "pid": proc.pid,
                                       "host": "127.0.0.1", "port": 1})
        with mock.patch.object(server_manager, "probe_capabilities", return_value=None):
            with mock.patch.object(server_manager, "_probe_status", return_value=503):
                self.assertEqual(server_manager.promote_late_servers(), [])
            with mock.patch.object(server_manager, "_probe_status", return_value=200):
                self.assertEqual(server_manager.promote_late_servers(), ["s"])
        self.assertEqual(server_manager._find_server("s")["status"], "running")


class UpdateComparisonTests(unittest.TestCase):
    def _check(self, runtime: str, version: str, latest: str) -> tuple[bool, bool]:
        fetched = {"ok": True, "tag": latest, "release_url": "u", "error": None}
        with mock.patch.object(runtime_updates, "load_cache", return_value={}), \
                mock.patch.object(runtime_updates, "save_cache"), \
                mock.patch.object(runtime_updates, "fetch_latest_release", return_value=fetched):
            info = runtime_updates.check_runtime_updates([{"id": runtime, "version": version}])["updates"][0]
        return info["update_available"], info["comparable"]

    def test_llama_cpp_version_lines(self) -> None:
        for version, latest, expected in (
            ("version: 4500 (abc1234)", "b6990", (True, True)),
            ("version: 6990 (1a2b3c4d)", "b6990", (False, True)),
            ("version: 6990 (1a2b3c4d)", "v1.2.0", (True, True)),
            ("version: 1.2.0-dev (build 1, commit 7b923e6)", "v1.2.0", (False, True)),
            ("version: 1.2.0-dev (build 9000, commit 7b923e6)", "v1.3.0", (True, True)),
            ("version: 1.2.0-dev (build 9000, commit 7b923e6)", "b9001", (True, True)),
            # A shallow clone's build number can't be compared with a build tag.
            ("version: 1.2.0-dev (build 1, commit 7b923e6)", "b9001", (False, False)),
            ("version: unknown", "b9001", (False, False)),
        ):
            with self.subTest(version=version, latest=latest):
                self.assertEqual(self._check("llama.cpp", version, latest), expected)

    def test_ollama_sentence(self) -> None:
        self.assertEqual(self._check("ollama", "ollama version is 0.12.3", "v0.12.4"), (True, True))
        self.assertEqual(self._check("ollama", "ollama version is 0.12.4", "v0.12.4"), (False, True))


class CutOffStreamTests(unittest.TestCase):
    def test_stream_without_an_end_is_an_error(self) -> None:
        cases = {
            openai_api: ({"choices": [{"index": 0, "delta": {"content": "The"}}]}, b"data: "),
            ollama_api: ({"message": {"content": "The"}}, b""),
            anthropic_api: ({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "The"}}, b"data: "),
        }
        for api, (chunk, prefix) in cases.items():
            with self.subTest(api=api.__name__):
                events = api.stream_events([prefix + json.dumps(chunk).encode()])
                self.assertEqual(next(events).text, "The")
                with self.assertRaises(GatewayError):
                    list(events)

    def test_done_without_a_finish_reason_is_still_a_normal_end(self) -> None:
        self.assertEqual([e.kind for e in openai_api.stream_events([b"data: [DONE]"])], ["finish"])


class SecretTests(unittest.TestCase):
    def test_accented_password_and_header(self) -> None:
        auth = AuthState(username="admin", token="pässwort")
        self.assertTrue(auth.credentials_ok("admin", "pässwort"))
        self.assertFalse(auth.credentials_ok("admin", "é"))
        self.assertFalse(auth.credentials_ok("admin", "\ud800"))
        # http.server hands header bytes over as Latin-1, whichever encoding was sent.
        for raw in ("pässwort".encode("utf-8"), "pässwort".encode("latin-1")):
            self.assertTrue(auth.supplied_token_ok({"X-Auth-Token": raw.decode("latin-1")}))
        self.assertFalse(auth.supplied_token_ok({"X-Auth-Token": "é"}))


@unittest.skipUnless(shutil.which("openssl"), "needs openssl to make a certificate")
class TLSTests(unittest.TestCase):
    def test_silent_connection_does_not_block_others(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = f"{tmp}/c.pem", f"{tmp}/k.pem"
            made = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                                   "-days", "1", "-subj", "/CN=localhost"], capture_output=True)
            if made.returncode:
                self.skipTest("openssl could not make a certificate")
            server = webui.make_server("127.0.0.1", 0, auth_state=AuthState(token=""), certfile=cert, keyfile=key)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        context = ssl.create_default_context()
        context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))
        with mock.patch.object(webui, "TLS_HANDSHAKE_TIMEOUT_SECONDS", 1.0), \
                socket.create_connection(server.server_address[:2]) as silent:
            with opener.open(f"https://127.0.0.1:{server.server_address[1]}/healthz", timeout=5) as response:
                self.assertEqual(response.status, 200)
            silent.settimeout(5)
            self.assertEqual(silent.recv(1), b"")  # dropped after the time limit


class InputTests(unittest.TestCase):
    def test_bad_endpoint_file_only_affects_itself(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, extra in (("good", {}), ("tags", {"tags": 5}), ("ctx", {"contextSize": float("inf")}),
                                ("caps", {"provider": "Ollama"})):
                Path(tmp, f"{name}.json").write_text(
                    json.dumps({"provider": "llamacpp", "baseUrl": "http://box:1", **extra}), encoding="utf-8")
            found = {e.name: e for e in remotes.list_endpoints(Path(tmp))}
        self.assertEqual({n: e.valid for n, e in found.items()}, {"good": True, "tags": False, "ctx": False, "caps": True})
        self.assertEqual(found["caps"].lane, remotes.LANE_REMOTE_HOST)

    def test_quadro_rtx_is_not_a_newer_rtx(self) -> None:
        for name, expected in (("Quadro RTX 4000", False), ("Quadro RTX 5000", False),
                               ("NVIDIA RTX 4000 Ada Generation", True), ("NVIDIA GeForce RTX 4090", True)):
            with self.subTest(name=name):
                self.assertEqual(smart_tune._prefers_bf16_kv({"primary_gpu": {"name": name, "vendor": "NVIDIA"}}), expected)


if __name__ == "__main__":
    unittest.main()
