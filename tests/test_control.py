from __future__ import annotations

import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

from inferencedeck.auth import SOCKET_TIMEOUT_SECONDS
from inferencedeck.control import ControlPlane
from inferencedeck.control_api import ControlRequestHandler


class ControlPlaneTests(unittest.TestCase):
    def test_status_contract_is_json_serializable(self) -> None:
        with mock.patch("inferencedeck.control.list_servers", return_value=[{"id": "one", "running": True}]):
            payload = ControlPlane().status()
        self.assertEqual(payload["version"], 1)
        self.assertEqual(payload["running_count"], 1)
        json.dumps(payload)

    def test_switch_is_refused_while_a_remote_endpoint_is_active(self) -> None:
        remote = mock.Mock(display_name="Thanatos")
        remote.to_dict.return_value = {}
        with mock.patch("inferencedeck.control.active_endpoint", return_value=remote), \
                mock.patch("inferencedeck.control.switch_to") as switch:
            self.assertFalse(ControlPlane().switch("llama")["success"])
        switch.assert_not_called()

    def test_suspend_is_delegated_by_id(self) -> None:
        with mock.patch("inferencedeck.control.suspend_server", return_value={"success": True}) as call:
            self.assertTrue(ControlPlane().suspend(server_id="abc")["success"])
        call.assert_called_once_with(server_id="abc", mode=None)


class ControlApiTests(unittest.TestCase):
    def setUp(self) -> None:
        handler = type("TestHandler", (ControlRequestHandler,), {})
        handler.control_plane = mock.Mock(spec=ControlPlane)
        handler.control_plane.status.return_value = {"version": 1, "running_count": 0, "servers": []}
        handler.control_plane.suspend.return_value = {"success": True, "message": "ok"}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.control = handler.control_plane

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_status_endpoint(self) -> None:
        with urllib.request.urlopen(self.base + "/api/status", timeout=2) as response:
            payload = json.load(response)
        self.assertEqual(payload["version"], 1)

    def test_suspend_endpoint(self) -> None:
        req = urllib.request.Request(
            self.base + "/api/suspend",
            data=json.dumps({"server_id": "abc"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as response:
            payload = json.load(response)
        self.assertTrue(payload["success"])
        self.control.suspend.assert_called_once_with(server_id="abc", mode=None)

    def test_invalid_json_is_400(self) -> None:
        req = urllib.request.Request(
            self.base + "/api/start", data=b"{", headers={"Content-Type": "application/json"}, method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=2)
        self.assertEqual(caught.exception.code, 400)

    def _status_code(self, req: urllib.request.Request) -> int:
        try:
            with urllib.request.urlopen(req, timeout=2) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            return exc.code

    def test_cross_site_simple_post_is_rejected(self) -> None:
        # A web page can send text/plain to localhost without a CORS preflight.
        req = urllib.request.Request(
            self.base + "/api/stop",
            data=json.dumps({"server_id": "abc"}).encode(),
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        self.assertEqual(self._status_code(req), 415)
        self.control.stop.assert_not_called()

    def test_foreign_host_header_is_rejected_without_auth(self) -> None:
        req = urllib.request.Request(self.base + "/api/status", headers={"Host": "rebind.example:80"})
        self.assertEqual(self._status_code(req), 403)
        self.control.status.assert_not_called()

    def test_loopback_host_headers_are_allowed(self) -> None:
        port = self.server.server_port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "localhost"):
            req = urllib.request.Request(self.base + "/api/status", headers={"Host": host})
            self.assertEqual(self._status_code(req), 200, host)

    def _switch(self, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(self.base + "/api/switch", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=2) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)

    def test_switch_endpoint(self) -> None:
        self.control.switch.return_value = {"success": True, "server": {"mode": "llama"}}
        self.assertEqual(self._switch({"mode": "llama", "drain_timeout": 30})[0], 200)
        self.control.switch.assert_called_once_with("llama", drain_timeout=30)

    def test_switch_can_be_exclusive(self) -> None:
        self.control.switch.return_value = {"success": True}
        self._switch({"mode": "llama", "exclusive": True})
        self.control.switch.assert_called_once_with("llama", drain_timeout=None, exclusive=True)

    def test_busy_switch_is_409(self) -> None:
        self.control.switch.return_value = {"success": False, "reason": "switch_busy", "error": "still serving qwen"}
        self.assertEqual(self._switch({"mode": "llama"})[0], 409)

    def test_switch_drain_timeout_is_bounded(self) -> None:
        for bad in (-1, 10_000, "30", True):
            with self.subTest(bad=bad):
                self.assertEqual(self._switch({"mode": "llama", "drain_timeout": bad})[0], 400)
        self.control.switch.assert_not_called()

    def test_stalled_connection_is_closed(self) -> None:
        self.assertEqual(ControlRequestHandler.timeout, SOCKET_TIMEOUT_SECONDS)
        self.server.RequestHandlerClass.timeout = 0.3  # this test's own handler subclass
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as conn:
            conn.sendall(b"POST /api/start HTTP/1.1\r\nHost: 127.0.0.1\r\n")  # headers never finish
            started = time.monotonic()
            try:
                while conn.recv(4096):
                    pass
            except (ConnectionResetError, ConnectionAbortedError):
                pass
            self.assertLess(time.monotonic() - started, 4)
        self.control.start.assert_not_called()

    def test_non_integer_log_lines_is_400(self) -> None:
        req = urllib.request.Request(self.base + "/api/logs?server_id=abc&lines=lots")
        self.assertEqual(self._status_code(req), 400)

class PerformanceControlTests(unittest.TestCase):
    def test_hardware_delegates(self) -> None:
        with mock.patch("inferencedeck.control.detect_system_hardware", return_value={"cpu": {"model": "test"}}):
            self.assertEqual(ControlPlane().hardware()["cpu"]["model"], "test")

    def test_fit_delegates_with_scope(self) -> None:
        plane = ControlPlane(project_root="/tmp/project", model_dirs=["/tmp/models"])
        with mock.patch("inferencedeck.control.run_fit_test", return_value={"success": True}) as call:
            self.assertTrue(plane.fit("demo", target_mib=2048)["success"])
        call.assert_called_once_with("demo", project_root="/tmp/project", model_dirs=["/tmp/models"], overrides=None, target_mib=2048)

    def test_benchmark_delegates_with_scope(self) -> None:
        plane = ControlPlane(project_root="/tmp/project", model_dirs=["/tmp/models"])
        with mock.patch("inferencedeck.control.active_endpoint", return_value=None), \
                mock.patch("inferencedeck.control.run_profile_benchmark", return_value={"success": True}) as call:
            self.assertTrue(plane.benchmark("demo", completion_tokens=64)["success"])
        call.assert_called_once_with("demo", project_root="/tmp/project", model_dirs=["/tmp/models"], overrides=None, completion_tokens=64)
