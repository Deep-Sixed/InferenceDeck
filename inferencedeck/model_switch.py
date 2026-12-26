"""Switch this machine to one model: release the other servers, then load it.

This is what the gateway's ``--switch-models`` asks for (``POST /api/switch``).
It runs here, in inferencedeck-web, not in a gateway, because several gateway
processes may share the machine: one gateway's view of its own requests says
nothing about a stream another gateway is serving. So a switch

- is serialized for the whole machine (a thread lock plus a lock file, so two
  web processes or a CLI can't interleave either);
- re-reads server state once it holds that lock, so a request that waited
  behind another switch to the same model just uses it;
- waits (bounded) until no gateway has a request running on a server it is
  about to release, reading every gateway's counts (see inflight.py), and
  reads both the servers and those counts again before each release, since
  the wait is long enough for someone else to release or start one;
- gives up with ``reason: "switch_busy"`` when that wait runs out, instead of
  stopping a server under a running request. Stopping one anyway is an
  explicit Release, never a side effect of a switch;
- checks the profile can be launched (it exists, its model and runtime are
  found) before releasing anything, and if the start still fails, restores
  the servers it released, so a switch that can't load its model doesn't
  leave the machine with none.

A gateway that picked a server just before it was released can still send it
one request that fails; the window is the gap between the last in-flight check
and the stop, not the drain time.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import server_manager as sm
from .fileio import lock_file, unlock_file
from .inflight import busy_servers

DRAIN_TIMEOUT_SECONDS = 120.0
MAX_DRAIN_TIMEOUT_SECONDS = 600.0
POLL_SECONDS = 0.25

_SWITCH_LOCK = threading.Lock()


@contextmanager
def switch_lock() -> Iterator[None]:
    with _SWITCH_LOCK:
        with open(sm.state_path().with_name("switch.lock"), "a+b") as fh:
            lock_file(fh)
            try:
                yield
            finally:
                unlock_file(fh)


def _live(server: dict[str, Any]) -> bool:
    return bool(server.get("running")) and not server.get("suspended")


def _ready(servers: list[dict[str, Any]], mode: str) -> dict[str, Any] | None:
    return next((s for s in servers if s.get("mode") == mode and _live(s)), None)


def _paused(servers: list[dict[str, Any]], mode: str) -> dict[str, Any] | None:
    return next((s for s in servers if s.get("mode") == mode and s.get("running") and s.get("suspended")), None)


def _parked(servers: list[dict[str, Any]], mode: str) -> dict[str, Any] | None:
    return next((s for s in servers if s.get("mode") == mode and s.get("status") == sm.PARKED), None)


def _give_back(result: dict[str, Any], released: list[str], project_root: Any, model_dirs: Any) -> dict[str, Any]:
    """A switch that failed after releasing servers: restore them, so it leaves what was running."""
    restored = [sid for sid in released
                if sm.restore_server(sid, project_root=project_root, model_dirs=model_dirs).get("success")]
    return {**result, "released": released, "restored": restored, "switched": False}


def switch_to(
    mode: str,
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    *,
    drain_timeout: float = DRAIN_TIMEOUT_SECONDS,
    exclusive: bool = False,
    busy: Callable[[], dict[str, int]] = busy_servers,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Make ``mode`` the one running local server, without cutting off gateway requests.

    If ``mode`` is already loaded next to others, they are left alone unless
    ``exclusive``: a gateway only needs the model up, a person picking a model
    in the tray wants it to be the only one.
    """

    if not mode:
        return {"success": False, "error": "mode is required"}
    with switch_lock():
        current = sm.list_servers()
        ready = _ready(current, mode)
        if ready and not exclusive:
            return {"success": True, "server": ready, "released": [], "switched": False}
        if not ready and not _paused(current, mode):
            # What restore/start would launch, prepared now: a profile that can't
            # launch must not cost the servers that are running.
            spec = (_parked(current, mode) or {}).get("restart") or {}
            prepared = sm.prepare_launch_command(
                str(spec.get("mode") or mode), project_root, model_dirs, dict(spec.get("overrides") or {}) or None)
            if not prepared.get("success"):
                return {"success": False, "error": f"Not switching to {mode}: {prepared.get('error')}", "released": []}
        released: list[str] = []
        deadline = clock() + drain_timeout
        while True:
            # Read again on every pass: during the wait, idle release or a person
            # may have released one of these, or started another. Paused servers
            # still hold their VRAM, so they are released too.
            current = sm.list_servers()
            pending = [s for s in current
                       if s.get("running") and s.get("mode") != mode and str(s["id"]) not in released]
            if not pending:
                break
            counts = busy()
            serving = {s.get("mode") or s["id"]: n for s in pending if (n := counts.get(str(s["id"]), 0))}
            if serving:
                if clock() >= deadline:
                    names = ", ".join(f"{name} ({n} request{'s' if n != 1 else ''})" for name, n in serving.items())
                    return _give_back({
                        "success": False,
                        "reason": "switch_busy",
                        "error": f"Not switching to {mode}: still serving {names} after {drain_timeout:g}s. Try again shortly.",
                        "busy": serving,
                    }, released, project_root, model_dirs)
                sleep(POLL_SECONDS)
                continue
            # Nothing was running on them a moment ago. Check again right before
            # releasing one, since a request may have started since.
            server = pending[0]
            if busy().get(str(server["id"])):
                continue  # back to waiting for it
            result = sm.release_gpu(server_id=server["id"])
            if result.get("success"):
                released.append(str(server["id"]))
            elif any(s["id"] == server["id"] and s.get("running") for s in sm.list_servers()):
                return _give_back({
                    "success": False,
                    "error": f"Could not release {server.get('mode')}: {result.get('error')}",
                }, released, project_root, model_dirs)
            # Otherwise someone else released it first, which is all we wanted.

        ready = _ready(current, mode)
        if ready:  # someone started it while we waited
            return {"success": True, "server": ready, "released": released, "switched": bool(released)}
        paused, parked = _paused(current, mode), _parked(current, mode)
        if paused:
            result = sm.resume_server(server_id=paused["id"])
        elif parked:
            result = sm.restore_server(parked["id"], project_root=project_root, model_dirs=model_dirs)
        else:
            result = sm.start_profile(mode, project_root=project_root, model_dirs=model_dirs)
        started = result.get("server") or {}
        if not result.get("success") and not started.get("running"):
            # Nothing came up in their place: bring back what was running.
            return _give_back(result, released, project_root, model_dirs)
        return {**result, "released": released, "switched": True}
