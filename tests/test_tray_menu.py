"""The menu every tray shares, and the launch decisions it offers."""

from __future__ import annotations

import unittest
from unittest import mock

from inferencedeck import tray
from inferencedeck.tray_menu import Entry, Shell, menu_entries, signature

GIB = 1024**3
RUNNING = {"id": "qwen-1", "mode": "qwen", "running": True, "status": "running", "port": 8080, "ctx_size": 8192,
           "host": "127.0.0.1", "runtime": "llama.cpp", "command_line": "llama-server -m qwen.gguf"}
OTHER = {**RUNNING, "id": "gemma-1", "mode": "gemma", "port": 8081}
QWEN = {"mode": "qwen", "name": "Qwen", "launchable": True, "model": {"name": "qwen.gguf", "size_bytes": 4 * GIB}}
BIG = {"mode": "big-12b", "name": "big-12b", "launchable": True, "auto": True, "model": {"name": "big-12b", "size_bytes": 12 * GIB}}
THANATOS = {"name": "thanatos", "display_name": "big-12b", "model": "big-12b", "summary": "Thanatos · Tailscale · Self-hosted",
            "lane": "remote_host", "transport": "tailscale", "selectable": True, "enabled": False}
COLAB = {**THANATOS, "name": "colab", "display_name": "Llama", "model": "llama", "summary": "Colab · Tailscale · Self-hosted"}
CLOUD = {"name": "oai", "display_name": "GPT", "lane": "true_cloud", "selectable": True, "enabled": False}


class MenuCase(unittest.TestCase):
    def make(self, servers=(), profiles=(QWEN, BIG), remotes=(THANATOS,), base_url="http://127.0.0.1:8716"):
        self.api = mock.Mock(spec=tray.ApiClient)
        self.api.base_url = base_url
        self.api.plan.return_value = {"success": True, "vram_plan": {"status": "fits"}}
        for call in ("start", "switch", "action", "remote", "idle", "set_runtime"):
            getattr(self.api, call).return_value = {"success": True}
        self.notes: list[str] = []
        self.c = tray.TrayController(self.api, self.notes.append, background=lambda fn: fn())
        self.c.state = tray.TrayState(servers=list(servers), profiles=list(profiles), remotes=list(remotes))
        self.c.refresh = mock.Mock()  # type: ignore[method-assign]
        self.shell = mock.Mock(spec=Shell(*[lambda *_: None] * 5))
        return self.c

    def menu(self) -> dict[str, Entry]:
        return {e.label: e for e in menu_entries(self.c, self.shell)}

    def sub(self, *path: str) -> dict[str, Entry]:
        found = self.menu()
        for label in path:
            found = {e.label: e for e in found[label].children}
        return found


class MenuTests(MenuCase):
    def test_picking_a_model_switches_to_it(self) -> None:
        self.make([RUNNING])
        models = self.sub("Model")
        self.assertTrue(models["Qwen — qwen.gguf (4.0 GB)"].checked)
        models["big-12b (12.0 GB)"].action()
        self.api.switch.assert_called_once_with("big-12b")
        models["Qwen — qwen.gguf (4.0 GB)"].action()  # already loaded, alone
        self.api.switch.assert_called_once()

    def test_picking_a_loaded_model_beside_another_makes_it_the_only_one(self) -> None:
        self.make([RUNNING, OTHER])
        self.sub("Model")["Qwen — qwen.gguf (4.0 GB)"].action()
        self.api.switch.assert_called_once_with("qwen")
        self.api.plan.assert_not_called()  # it is loaded: nothing to fit
        with mock.patch.object(tray.ApiClient, "request") as request:
            tray.ApiClient().switch("qwen")
        self.assertEqual(request.call_args.args, ("/api/switch", {"mode": "qwen", "exclusive": True}))

    def test_models_larger_than_the_gpu_are_marked(self) -> None:
        self.make()
        self.c.gpus = [{"name": "3060 Ti", "vram_total_bytes": 8 * GIB, "vram_used_bytes": GIB}]
        self.assertIn("big-12b (12.0 GB) · too big for this GPU", self.sub("Model"))
        self.assertIn("GPU memory: 1.0 of 8.0 GB used", self.menu())

    def test_every_server_can_be_controlled(self) -> None:
        self.make([RUNNING, OTHER])
        [other] = self.sub("Other servers").values()
        {e.label: e for e in other.children}["Release GPU"].action()
        self.api.action.assert_called_once_with("release", "gemma-1", None)
        self.menu()["Live logs"].action()
        self.shell.open_web.assert_called_once_with("/#logs=qwen-1")

    def test_auto_release_choices(self) -> None:
        self.make([{**RUNNING, "idle_release_seconds": 900}])
        items = self.sub("Auto-release GPU when idle")
        self.assertTrue(items["After 15 minutes"].checked)
        items["Off"].action()
        items["Use the app default"].action()
        self.assertEqual(self.api.idle.call_args_list, [mock.call("qwen-1", 0), mock.call("qwen-1", None)])

    def test_start_last_uses_the_newest_model_that_loaded(self) -> None:
        past = {"running": False, "status": "stopped"}
        self.make([
            {**past, "id": "1", "mode": "qwen", "started_at": "2026-01-01", "ready_at": "x", "overrides": {"ctx_size": 32768}},
            {**past, "id": "2", "mode": "big-12b", "started_at": "2026-01-02", "ready_at": None},  # never came up
            {**past, "id": "3", "mode": "deleted", "started_at": "2026-01-03", "ready_at": "x"},
        ])
        self.menu()["Start qwen"].action()
        self.api.start.assert_called_once_with("qwen", overrides={"ctx_size": 32768})

    def test_chat_ui_only_where_this_machine_can_open_it(self) -> None:
        self.assertEqual(tray.chat_url(RUNNING, "http://127.0.0.1:8716"), "http://127.0.0.1:8080/")
        self.assertIsNone(tray.chat_url(RUNNING, "http://thanatos:8716"))
        self.assertEqual(tray.chat_url({**RUNNING, "host": "0.0.0.0"}, "http://thanatos:8716"), "http://thanatos:8080/")
        self.assertIsNone(tray.chat_url({**RUNNING, "runtime": "mlc-llm"}, "http://127.0.0.1:8716"))
        self.assertIsNone(tray.chat_url({**RUNNING, "suspended": True}, "http://127.0.0.1:8716"))

    def test_files_and_gateway_only_for_a_local_instance(self) -> None:
        self.make()
        self.assertIn("Open config file", self.menu())
        self.make(base_url="http://thanatos:8716")
        self.assertNotIn("Open config file", self.menu())
        self.assertNotIn("Gateway (OpenAI & Anthropic API)", self.menu())

    def test_details_fill_runtime_machines_and_problems(self) -> None:
        self.make()
        self.c.details = {
            "runtime": {"requested": "cuda", "selected": {"label": "CUDA"}, "candidates": [
                {"id": "cuda", "label": "CUDA", "compatible": True, "selected": True},
                {"id": "avx2", "label": "AVX2", "compatible": False, "incompatible_reason": "needs AVX2"}]},
            "fleet": {"peers": [{}], "hosts": [
                {"name": "friday", "local": True, "reachable": True, "free_vram_bytes": 2 * GIB, "servers": []},
                {"name": "thanatos", "reachable": False}]},
            "config": {"errors": [{"file": "/x/config.json", "message": "bad port"}]},
        }
        builds = self.sub("llama.cpp runtime")
        self.assertTrue(builds["CUDA"].checked and not builds["Automatic"].checked)
        self.assertFalse(builds["AVX2 — needs AVX2"].enabled)
        builds["Automatic"].action()
        self.api.set_runtime.assert_called_once_with("auto")
        self.assertIn("friday (this machine): nothing loaded · 2.0 GB free", self.sub("Machines"))
        self.assertIn("thanatos: offline", self.sub("Machines"))
        self.assertIn("config.json: bad port", self.sub("⚠ Configuration problems"))

    def test_offline_menu_still_opens_and_exits(self) -> None:
        self.make()
        self.c.state = tray.TrayState(error="down")
        menu = self.menu()
        self.assertFalse(menu["Model"].enabled or menu["Stop server"].enabled)
        self.assertTrue(menu["Exit tray"].enabled and menu["Open Web UI"].enabled)

    def test_signature_follows_what_items_act_on(self) -> None:
        self.make([RUNNING])
        before = signature(self.c)
        self.assertEqual(before, signature(self.c))
        self.c.state = tray.TrayState(servers=[{**RUNNING, "id": "qwen-2"}], profiles=[QWEN, BIG], remotes=[THANATOS])
        self.assertNotEqual(before, signature(self.c))  # looks the same, but it's another process


class OfferTests(MenuCase):
    def test_a_model_too_big_for_this_gpu_is_offered_elsewhere_first(self) -> None:
        self.make([RUNNING], remotes=[COLAB, CLOUD, THANATOS])
        self.api.plan.return_value = {"success": True, "vram_plan": {"status": "too_big", "message": "Needs 12000 MiB."}}
        self.c.switch("big-12b")
        self.api.switch.assert_not_called()
        labels = [label for label, _ in self.c.offer.choices]
        # The machine serving this model first; a paid cloud model is never suggested.
        self.assertEqual(labels, ["Use big-12b (Thanatos · Tailscale · Self-hosted) instead",
                                  "Use Llama (Colab · Tailscale · Self-hosted) instead", "Start here anyway"])
        self.sub("⚠ big-12b is too big for this GPU")[labels[0]].action()
        self.api.remote.assert_called_once_with("enable", "thanatos")
        self.assertIsNone(self.c.offer)

    def test_start_here_anyway(self) -> None:
        self.make()
        self.api.plan.return_value = {"success": True, "vram_plan": {"status": "too_big"}}
        self.c.switch("big-12b")
        dict(self.c.offer.choices)["Start here anyway"]()
        self.api.switch.assert_called_once_with("big-12b")

    def test_a_gpu_conflict_offers_to_release_the_other_model(self) -> None:
        self.make([RUNNING])
        plan = {"running": [{"id": "qwen-1", "mode": "qwen"}], "release": ["qwen-1"]}
        self.api.start.side_effect = tray.ApiError("no room", 409, {"reason": "vram_conflict", "vram_plan": plan})
        self.c.start("gemma")
        self.api.start.side_effect = None
        dict(self.c.offer.choices)["Release qwen and start"]()
        self.api.start.assert_called_with("gemma", release_conflicts=True)
        self.assertIsNone(self.c.offer)

    def test_a_second_decision_after_the_first_still_works(self) -> None:
        self.make([RUNNING], remotes=[])
        conflict = tray.ApiError("no room", 409, {"reason": "vram_conflict", "vram_plan": {}})
        self.api.plan.return_value = {"success": True, "vram_plan": {"status": "too_big"}}
        self.api.start.side_effect = [conflict, tray.ApiError("busy", 409, {"reason": "vram_busy", "vram_plan": {}}), {"success": True}]
        self.c.start("gemma")
        dict(self.c.offer.choices)["Start here anyway"]()
        dict(self.c.offer.choices)["Release the other models and start"]()
        dict(self.c.offer.choices)["Start anyway"]()
        self.api.start.assert_called_with("gemma", release_conflicts=True, force=True)
        self.assertIsNone(self.c.offer)

    def test_a_forced_switch_is_never_offered_what_a_switch_cannot_do(self) -> None:
        self.make([RUNNING], remotes=[])
        self.api.plan.return_value = {"success": True, "vram_plan": {"status": "too_big"}}
        self.api.switch.side_effect = tray.ApiError("no room", 409, {"reason": "vram_conflict", "vram_plan": {}})
        self.c.switch("big-12b")
        dict(self.c.offer.choices)["Start here anyway"]()
        self.assertIsNone(self.c.offer)
        self.assertEqual(self.notes[-1], "no room")

    def test_a_busy_gpu_never_offers_to_release(self) -> None:
        self.make([RUNNING], remotes=[])
        self.api.action.side_effect = tray.ApiError("busy", 409, {"reason": "vram_busy", "vram_plan": {}})
        self.c.act("restart")
        self.assertEqual([label for label, _ in self.c.offer.choices], ["Start anyway"])

    def test_other_errors_are_only_reported(self) -> None:
        self.make()
        self.api.switch.side_effect = tray.ApiError("still serving qwen", 409, {"reason": "switch_busy"})
        self.c.switch("qwen")
        self.assertIsNone(self.c.offer)
        self.assertEqual(self.notes[-1], "still serving qwen")


class TailscaleTests(MenuCase):
    def test_menu_says_when_other_machines_are_out_of_reach(self) -> None:
        self.make()
        self.c.details["tailscale"] = {"connected": False, "message": "Tailscale is not connected"}
        self.assertIn("⚠ Tailscale is not connected: other machines can't be reached", self.menu())
        self.assertIn("big-12b (Thanatos · Tailscale · Self-hosted) — Tailscale is off", self.sub("Remote & cloud models"))
        self.c.toggle_remote(THANATOS)
        self.assertIn("Tailscale is not connected", self.notes[0])
        self.c.details["tailscale"] = {"connected": True, "message": "Tailscale connected", "address": "100.1.2.3"}
        self.assertIn("Tailscale connected (100.1.2.3)", self.sub("System"))

    def test_an_unreachable_tailnet_instance_checks_this_machine(self) -> None:
        self.make(base_url="http://100.64.0.9:8716")
        del self.c.refresh  # the real one
        self.api.status.side_effect = tray.ApiError("not reachable")
        with mock.patch.object(tray, "tailscale_status", return_value={"connected": False, "message": "Tailscale is not running"}):
            self.c.refresh()
        self.assertEqual(self.c.tailscale_problem(), "Tailscale is not running")


class RefreshTests(MenuCase):
    def test_slow_details_load_once_a_minute_and_survive_a_missing_one(self) -> None:
        self.make()
        del self.c.refresh
        self.api.status.return_value = {"servers": []}
        self.api.profiles.return_value = [QWEN]
        self.api.remotes.return_value = []
        self.api.telemetry.return_value = {"gpus": []}
        self.api.detail.side_effect = lambda path: (_ for _ in ()).throw(tray.ApiError("404")) if "tailscale" in path else {"ok": 1}
        with mock.patch.object(tray.ApiClient, "healthy", return_value=False):
            self.c.refresh()
            self.c.refresh()
        self.api.profiles.assert_called_once()
        self.assertEqual(self.api.detail.call_count, len(tray.DETAIL_PATHS))
        self.assertEqual(set(self.c.details), set(tray.DETAIL_PATHS) - {"tailscale"})
        self.assertEqual(self.c.state.profiles, [QWEN])

    def test_without_models_only_the_model_list_is_asked_for_again(self) -> None:
        self.make()
        del self.c.refresh
        self.api.status.return_value = {"servers": []}
        self.api.profiles.side_effect = [[], [], [QWEN]]
        self.api.remotes.return_value = []
        self.api.telemetry.return_value = {"gpus": []}
        self.api.detail.return_value = {}
        with mock.patch.object(tray.ApiClient, "healthy", return_value=False):
            for _ in range(4):
                self.c.refresh()
            self.assertEqual(self.api.detail.call_count, len(tray.DETAIL_PATHS))
            self.assertEqual(self.c.state.profiles, [QWEN])
            self.api.status.side_effect = [tray.ApiError("down"), {"servers": []}]
            self.api.profiles.side_effect = [[QWEN]]
            self.c.refresh()
            self.c.refresh()  # back up: load everything again
        self.assertEqual(self.api.detail.call_count, 2 * len(tray.DETAIL_PATHS))


if __name__ == "__main__":
    unittest.main()
