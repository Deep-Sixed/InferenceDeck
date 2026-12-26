from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backends import (
    LAUNCHABLE_RUNTIMES,
    detect_koboldcpp,
    detect_llama_cpp,
    detect_mlc_llm,
    detect_runtime,
    detect_vllm_cpp,
)
from .capabilities import profile_capabilities, resolve_projector, with_served
from .config import AppConfig
from .fileio import atomic_write_text, lock_file as _lock_file, unlock_file as _unlock_file
from .gpu_budget import estimate_server_vram_mib, live_free_mib, plan_start
from .hardware import detect_system_hardware
from .inflight import busy_servers
from .llama_args import LaunchCommand, build_llama_server_args
from .koboldcpp_args import build_koboldcpp_args
from .llama_flags import supported_flags
from .mlc_llm_args import build_mlc_llm_serve_args
from .vllm_cpp_args import build_vllm_cpp_server_args
from .paths import cache_dir, find_project_root, is_windows
from .profile_resolver import ResolvedProfile, resolve_profiles
from .proc import run as run_hidden
from .sampling import layer_sampling_preset, request_defaults
from .telemetry import emit as emit_event


STATE_FILENAME = "servers.json"
# A parked server was stopped to free its GPU memory; its record keeps the
# restart spec (mode + overrides) so Restore can bring it back.
PARKED = "parked"
RESTORING = "restoring"
# The process ended without a Stop from us (crash, killed outside InferenceDeck).
EXITED = "exited"
CONTEXT_PRESETS = (8192, 16384, 32768, 65536, 131072)
LOG_DIRNAME = "logs"
# Large GGUFs on slow disks routinely take over a minute to load; a short
# deadline marks healthy servers as startup_timeout.
DEFAULT_READY_TIMEOUT_SECONDS = 120
MIN_READY_TIMEOUT_SECONDS = 15
# llama-server /props modality keys mapped to input modalities.
_PROPS_MODALITIES = (("vision", "image"), ("audio", "audio"), ("video", "video"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def state_path() -> Path:
    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root / STATE_FILENAME


def log_dir() -> Path:
    path = cache_dir() / LOG_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_state() -> dict[str, Any]:
    path = state_path()
    if not path.is_file():
        return {"servers": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"servers": []}


def write_state(state: dict[str, Any]) -> None:
    atomic_write_text(state_path(), json.dumps(state, indent=2) + "\n")


# Guards read-modify-write of servers.json. The RLock covers threads in this
# process; the file lock covers other processes (e.g. the CLI next to the daemon).
_STATE_LOCK = threading.RLock()
_STATE_DEPTH = threading.local()


@contextmanager
def state_lock() -> Iterator[None]:
    with _STATE_LOCK:
        depth = getattr(_STATE_DEPTH, "value", 0)
        _STATE_DEPTH.value = depth + 1
        try:
            if depth:
                # Re-entered from this thread: the file lock is already held.
                yield
                return
            lock_path = state_path().with_suffix(".lock")
            with open(lock_path, "a+b") as fh:
                _lock_file(fh)
                try:
                    yield
                finally:
                    _unlock_file(fh)
        finally:
            _STATE_DEPTH.value = depth


def _mutate_state(change: Callable[[dict[str, Any]], bool | None]) -> None:
    """Apply ``change`` to the current state under the lock; write unless it returns False."""
    with state_lock():
        state = read_state()
        state.setdefault("servers", [])
        if change(state) is not False:
            write_state(state)


# Serializes start_profile's check-then-launch. Separate from the state lock,
# which is only held briefly, so status polls never wait on a server start.
_LAUNCH_LOCK = threading.Lock()


@contextmanager
def launch_lock() -> Iterator[None]:
    with _LAUNCH_LOCK:
        with open(state_path().with_name("launch.lock"), "a+b") as fh:
            _lock_file(fh)
            try:
                yield
            finally:
                _unlock_file(fh)


WILDCARD_HOSTS = {"0.0.0.0", "::", ""}


def _same_listener(server: dict[str, Any], host: str, port: int) -> bool:
    """Whether ``server`` listens where a new server on host:port would."""
    if int(server.get("port") or 0) != port:
        return False
    other = str(server.get("host") or "")
    return other == host or other in WILDCARD_HOSTS or host in WILDCARD_HOSTS


def _port_is_a_default(prepared: dict[str, Any], overrides: dict[str, Any] | None) -> bool:
    """Nobody chose this launch's port, so another one will do."""
    if (overrides or {}).get("port") is not None:
        return False
    resolved = prepared.get("profile") or {}
    chosen = (resolved.get("profile") or {}).get("recommended_params")
    return bool(resolved.get("auto")) or (chosen is not None and chosen.get("port") is None)


def _next_free_port(host: str, after: int, servers: list[dict[str, Any]]) -> int | None:
    """The first port above ``after`` that no tracked server in ``servers`` or other program listens on."""
    for port in range(after + 1, min(after + 101, 65536)):
        if any(_same_listener(s, host, port) for s in servers):
            continue
        try:
            socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET).close()
        except OSError:
            continue
        return port
    return None


def _windows_pid_alive(pid: int) -> bool:
    """Ask the kernel directly; the status poll runs often, so no tasklist.exe per check."""
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Exists but belongs to someone we can't query (e.g. another user).
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _windows_creation_time(pid: int) -> str | None:
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        created = times[0]
        return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
    finally:
        kernel32.CloseHandle(handle)


def process_identity(pid: int | None) -> str | None:
    """A token that tells this process apart from a later one given the same PID.

    It is the process start time (plus the boot id on Linux, whose start time
    counts from boot). None when it can't be read; callers then fall back to
    the PID alone.
    """
    if not pid:
        return None
    pid = int(pid)
    try:
        if is_windows():
            return _windows_creation_time(pid)
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii") as f:
                # Field 22 (starttime); fields are counted after the ")" that ends comm.
                start = f.read().rpartition(")")[2].split()[19]
            with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
                return f"{f.read().strip()}:{start}"
        except FileNotFoundError:
            pass
        result = run_hidden(
            ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5, check=False
        )
        return result.stdout.strip() or None
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


def _is_same_process(pid: int | None, identity: str | None) -> bool:
    """False only when ``pid`` now provably belongs to a different process than ``identity``."""
    if not identity:
        return True  # records written before identities were kept
    current = process_identity(pid)
    return current is None or current == identity


def server_alive(server: dict[str, Any]) -> bool:
    """The record's process is still running, and it is the process we started."""
    pid = server.get("pid")
    return pid_is_running(pid) and _is_same_process(pid, server.get("pid_identity"))


def pid_is_running(pid: int | None) -> bool:
    if not pid:
        return False
    if is_windows():
        return _windows_pid_alive(int(pid))
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    # A killed-but-unreaped child becomes a zombie; os.kill(pid, 0) still
    # succeeds for it. Treat zombies as dead so Stop reports success and the
    # server list doesn't show a corpse as running. Linux exposes state in
    # /proc; macOS/BSD have no /proc, so ask ps instead.
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="ascii") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        pass
    except (OSError, IndexError):
        return True
    try:
        result = run_hidden(
            ["ps", "-o", "stat=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    stat = result.stdout.strip()
    if result.returncode != 0 and not stat:
        return False
    return not stat.startswith("Z")


def _wait_gone(pid: int, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if not pid_is_running(pid):
            return True
        time.sleep(0.25)
    return False


def tail_file(path: str | Path | None, lines: int = 120) -> str:
    """The last ``lines`` lines, read from the end so a huge log is never loaded whole."""
    if not path:
        return ""
    file_path = Path(path)
    if not file_path.is_file():
        return ""
    try:
        with file_path.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            # Assume generous 512-byte lines; at most 4 MiB is read either way.
            window = min(size, max(64 * 1024, lines * 512), 4 * 1024 * 1024)
            f.seek(size - window)
            data = f.read(window)
    except OSError as exc:
        return f"Could not read {file_path}: {exc}"
    text = data.decode("utf-8", errors="replace")
    kept = text.splitlines(keepends=True)
    if window < size and kept:
        kept = kept[1:]  # the first line was cut by the window
    return "".join(kept[-lines:])


def list_servers() -> list[dict[str, Any]]:
    prune_stale_servers()
    state = read_state()
    servers = []
    for server in state.get("servers", []):
        item = dict(server)
        item["running"] = server_alive(item)
        servers.append(item)
    return servers


def _restore_in_progress(record: dict[str, Any]) -> bool:
    """The process that claimed this record for Restore is still running."""
    owner = record.get("restoring_by") or {}
    return server_alive({"pid": owner.get("pid"), "pid_identity": owner.get("identity")})


def prune_stale_servers() -> None:
    """Turn records whose process has exited into history.

    The record is kept (so its logs stay reachable and the history limit has
    something to cap) but its PID is cleared: once the process is gone the PID
    can be reused by an unrelated process, which must never look like ours.
    trim_server_history drops the oldest history records.
    """

    replaced: list[dict[str, Any]] = []

    def change(state: dict[str, Any]) -> bool:
        changed = False
        for server in list(state["servers"]):
            if server.get("status") == RESTORING and not _restore_in_progress(server):
                # Whoever was restoring it is gone. If the new server came up this
                # record is spent; otherwise it goes back to being restorable.
                if any(s.get("mode") == server.get("mode") and server_alive(s) for s in state["servers"]):
                    state["servers"].remove(server)
                    replaced.append(server)
                else:
                    server["status"] = PARKED
                    server.pop("restoring_by", None)
                changed = True
                continue
            pid = server.get("pid")
            # server_alive also treats a PID now owned by another process as gone.
            if not pid or server_alive(server):
                continue
            server.update({"pid": None, "pid_identity": None, "last_pid": pid, "running": False, "suspended": False})
            if server.get("status") not in ("stopped", "startup_timeout"):
                server["status"] = EXITED
            server.setdefault("stopped_at", _now())
            changed = True
        return changed

    _mutate_state(change)
    _delete_logs(replaced)


def trim_server_history(limit: int = 5) -> None:
    """Cap non-running records at ``limit``, keeping the newest. Running and parked servers are never dropped."""

    def change(state: dict[str, Any]) -> bool:
        servers = state["servers"]
        # Parked records are not history: they are how Restore finds the server.
        running = [server_alive(s) or s.get("status") in (PARKED, RESTORING) for s in servers]
        idle = [i for i, alive in enumerate(running) if not alive]
        excess = len(servers) - max(limit, running.count(True))
        if excess <= 0 or not idle:
            return False
        dropped = set(idle[: min(excess, len(idle))])
        removed.extend(s for i, s in enumerate(servers) if i in dropped)
        state["servers"] = [s for i, s in enumerate(servers) if i not in dropped]
        return True

    removed: list[dict[str, Any]] = []
    _mutate_state(change)
    _delete_logs(removed)


def _delete_logs(records: list[dict[str, Any]]) -> None:
    """Delete the log files of dropped history records (only files in our log dir)."""
    root = log_dir().resolve()
    for record in records:
        for key in ("stdout_log", "stderr_log"):
            path = record.get(key)
            if not path:
                continue
            try:
                resolved = Path(path).resolve()
                if resolved.parent == root:
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass


def _find_server(server_id: str | None = None, mode: str | None = None) -> dict[str, Any] | None:
    servers = list_servers()
    if server_id:
        return next((s for s in servers if s.get("id") == server_id), None)
    if mode:
        # A live server first, then a parked one; exited history records are
        # only reachable by id.
        matches = [s for s in servers if s.get("mode") == mode]
        live = next((s for s in matches if s.get("running")), None)
        return live or next((s for s in matches if s.get("status") in (PARKED, RESTORING)), None)
    return None


def stop_server(server_id: str | None = None, mode: str | None = None, timeout: int = 10) -> dict[str, Any]:
    server = _find_server(server_id, mode)
    if not server:
        return {"success": True, "message": "No tracked server matched the request."}

    if server.get("status") == PARKED:
        _remove_server(server["id"])
        return {"success": True, "message": f"Forgot parked server {server['id']}."}

    raw_pid = server.get("pid")
    if not raw_pid:
        return {"success": True, "message": "Tracked server has no PID to stop."}
    pid = int(raw_pid)
    if not server_alive(server):
        _update_server(server["id"], {"status": "stopped", "running": False, "suspended": False, "stopped_at": _now()})
        return {"success": True, "message": f"Tracked PID {pid} is no longer running."}

    # Tells a start still waiting for this server that it didn't fail on its own.
    _update_server(server["id"], {"stop_requested": True})
    if is_windows():
        cmd = ["taskkill", "/PID", str(pid), "/T", "/F"]
    else:
        if server.get("suspended"):
            # A SIGSTOPped process leaves SIGTERM pending until continued, which
            # would always end in the SIGKILL fallback. Wake it so it can exit cleanly.
            import signal

            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
        cmd = ["kill", str(pid)]
    try:
        result = run_hidden(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        still_running = pid_is_running(pid)
        _update_server(
            server["id"],
            {
                "status": "stop_failed",
                "running": still_running,
                "stopped_at": _now(),
                "stop_stdout": "",
                "stop_stderr": str(exc),
            },
        )
        emit_event("server.stop_failed", server, reason=str(exc))
        return {
            "success": False,
            "message": str(exc),
            "server": _find_server(server["id"]),
        }

    if result.returncode != 0:
        still_running = pid_is_running(pid)
        _update_server(
            server["id"],
            {
                "status": "stop_failed",
                "running": still_running,
                "stopped_at": _now(),
                "stop_stdout": result.stdout.strip(),
                "stop_stderr": result.stderr.strip(),
            },
        )
        emit_event("server.stop_failed", server, reason=f"exit status {result.returncode}")
        return {
            "success": False,
            "message": result.stdout.strip() or result.stderr.strip() or f"taskkill returned {result.returncode} for PID {pid}.",
            "server": _find_server(server["id"]),
        }

    def _stopped_ok(message: str) -> dict[str, Any]:
        _update_server(
            server["id"],
            {
                "status": "stopped",
                "running": False,
                "suspended": False,
                "stopped_at": _now(),
                "stop_stdout": result.stdout.strip(),
                "stop_stderr": result.stderr.strip(),
            },
        )
        emit_event("server.stopped", server)
        return {"success": True, "message": message, "server": _find_server(server["id"])}

    if _wait_gone(pid, 5):
        return _stopped_ok(result.stdout.strip() or result.stderr.strip() or f"Stopped PID {pid}.")

    # SIGTERM was ignored. Windows taskkill already forced (/F); on POSIX
    # escalate to SIGKILL so the Stop button can't be defeated by a hung server.
    if not is_windows():
        run_hidden(["kill", "-9", str(pid)], capture_output=True, text=True, timeout=timeout, check=False)
        if _wait_gone(pid, 3):
            return _stopped_ok(f"Stopped PID {pid} with SIGKILL after it ignored SIGTERM.")

    _update_server(
        server["id"],
        {
            "status": "stop_failed",
            "running": True,
            "stopped_at": _now(),
            "stop_stdout": result.stdout.strip(),
            "stop_stderr": result.stderr.strip(),
        },
    )
    emit_event("server.stop_failed", server, reason="did not exit")
    return {
        "success": False,
        "message": f"PID {pid} did not exit after SIGTERM and SIGKILL.",
        "server": _find_server(server["id"]),
    }



def _set_process_suspended(pid: int, suspended: bool, identity: str | None = None) -> tuple[bool, str]:
    if not pid_is_running(pid) or not _is_same_process(pid, identity):
        return False, f"PID {pid} is not running."
    if is_windows():
        import ctypes

        PROCESS_SUSPEND_RESUME = 0x0800
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        ntdll = ctypes.WinDLL("ntdll")
        handle = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, int(pid))
        if not handle:
            return False, f"OpenProcess failed for PID {pid}."
        try:
            fn = ntdll.NtSuspendProcess if suspended else ntdll.NtResumeProcess
            status = int(fn(handle))
            if status != 0:
                return False, f"NT process state change failed with status 0x{status & 0xffffffff:08x}."
        finally:
            kernel32.CloseHandle(handle)
    else:
        import signal

        os.kill(int(pid), signal.SIGSTOP if suspended else signal.SIGCONT)
    return True, (f"Suspended PID {pid}." if suspended else f"Resumed PID {pid}.")


def suspend_server(server_id: str | None = None, mode: str | None = None) -> dict[str, Any]:
    server = _find_server(server_id, mode)
    if not server:
        return {"success": False, "error": "No tracked server matched the request."}
    pid = int(server.get("pid") or 0)
    success, message = _set_process_suspended(pid, True, server.get("pid_identity"))
    if success:
        _update_server(server["id"], {"status": "suspended", "running": True, "suspended": True})
        emit_event("server.suspended", server)
    return {"success": success, "message" if success else "error": message, "server": _find_server(server["id"])}


def resume_server(server_id: str | None = None, mode: str | None = None) -> dict[str, Any]:
    server = _find_server(server_id, mode)
    if not server:
        return {"success": False, "error": "No tracked server matched the request."}
    pid = int(server.get("pid") or 0)
    success, message = _set_process_suspended(pid, False, server.get("pid_identity"))
    if success:
        _update_server(server["id"], {"status": "running", "running": True, "suspended": False})
        emit_event("server.resumed", server)
    return {"success": success, "message" if success else "error": message, "server": _find_server(server["id"])}

def _update_server(server_id: str, patch: dict[str, Any]) -> None:
    def change(state: dict[str, Any]) -> bool:
        servers = state["servers"]
        for idx, server in enumerate(servers):
            if server.get("id") == server_id:
                servers[idx] = {**server, **patch}
                return True
        return False

    _mutate_state(change)


def _upsert_server(server: dict[str, Any]) -> None:
    def change(state: dict[str, Any]) -> None:
        servers = state["servers"]
        for idx, existing in enumerate(servers):
            if existing.get("id") == server.get("id"):
                servers[idx] = server
                return
        servers.append(server)

    _mutate_state(change)


def _remove_server(server_id: str) -> None:
    def change(state: dict[str, Any]) -> bool:
        servers = state["servers"]
        removed.extend(s for s in servers if s.get("id") == server_id)
        state["servers"] = [s for s in servers if s.get("id") != server_id]
        return bool(removed)

    removed: list[dict[str, Any]] = []
    _mutate_state(change)
    _delete_logs(removed)


# vllm.cpp loads and warms the model before it binds, which takes noticeably
# longer than llama-server (about 53 s cold for a 27B on its reference box).
# MLC LLM may first download HF:// weights and JIT-compile a model library.
# KoboldCpp's one-file builds unpack themselves before loading, and its default
# autofit probes memory first, so it gets more time than llama-server.
READY_TIMEOUT_SECONDS = {
    "llama.cpp": DEFAULT_READY_TIMEOUT_SECONDS, "vllm.cpp": 180, "mlc-llm": 600, "koboldcpp": 180,
}


def http_base(host: str | None, port: int) -> str:
    """``http://host:port`` for reaching a server bound to ``host`` from this machine.

    A wildcard bind is reached on the matching loopback address, and an IPv6
    literal is bracketed, as URLs require (``http://[::1]:8080``).
    """
    host = str(host or "").strip().strip("[]")
    if host in {"", "0.0.0.0"}:
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{int(port)}"



def _probe_status(url: str) -> int | None:
    """HTTP status for ``url``, or None when nothing answered."""
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:
        return None


def wait_until_ready(
    host: str, port: int, pid: int, timeout_seconds: int = DEFAULT_READY_TIMEOUT_SECONDS
) -> bool:
    """Wait for the server to report ready.

    llama-server answers /health with 503 while the model loads and 200 once it
    can serve. Servers without /health (404/405) fall back to /v1/models.
    """
    deadline = time.time() + max(int(timeout_seconds), MIN_READY_TIMEOUT_SECONDS)
    base = http_base(host, port)
    path = "/health"
    while time.time() < deadline:
        if not pid_is_running(pid):
            return False
        status = _probe_status(base + path)
        if status is not None and 200 <= status < 300:
            return True
        if path == "/health" and status in {404, 405, 501}:
            path = "/v1/models"
            continue
        time.sleep(1)
    return False


def _ready_patch(server: dict[str, Any]) -> dict[str, Any]:
    """The record changes for a server that has just become ready."""
    patch: dict[str, Any] = {"status": "running", "running": True, "ready_at": _now()}
    caps = probe_capabilities(server["host"], server["port"])
    if caps:
        patch["capabilities"] = with_served(server.get("capabilities"), caps)
        extra = _capability_warnings(caps, server.get("ctx_size"))
        if extra:
            patch["warnings"] = list(server.get("warnings") or []) + extra
    return patch


def _finish_start(server_id: str, patch: dict[str, Any], ready: bool) -> bool:
    """Record how a start ended; False if the server was stopped or released meanwhile.

    A start waits for minutes without holding a lock, so by now someone may have
    stopped, released or paused the server. Their status wins over ours.
    """
    applied = False

    def change(state: dict[str, Any]) -> bool:
        nonlocal applied
        record = next((s for s in state["servers"] if s.get("id") == server_id), None)
        if record is None or record.get("status") in ("stopped", PARKED, RESTORING):
            return False
        if record.get("stop_requested") and not ready:
            return False
        applied = True
        kept = {k: v for k, v in patch.items() if k != "status"} if record.get("suspended") else patch
        record.update(kept)
        return True

    _mutate_state(change)
    return applied


def promote_late_servers() -> list[str]:
    """Mark servers that became ready after their start stopped waiting as running.

    Without this a slow load stays "startup_timeout" for good, and idle release
    never looks at it. A "starting" record is only taken over once its start
    must have given up (e.g. inferencedeck-web restarted while it waited).
    """
    promoted = []
    for server in list_servers():
        if not server.get("running") or server.get("suspended"):
            continue
        if server.get("status") == "starting":
            limit = READY_TIMEOUT_SECONDS.get(server.get("runtime") or "llama.cpp", DEFAULT_READY_TIMEOUT_SECONDS)
            try:
                age = time.time() - datetime.fromisoformat(str(server.get("started_at"))).timestamp()
            except ValueError:
                continue
            if age < limit + 60:
                continue
        elif server.get("status") != "startup_timeout":
            continue
        base = http_base(server.get("host"), int(server.get("port") or 8080))
        status = _probe_status(base + "/health")
        if status in {404, 405, 501}:
            status = _probe_status(base + "/v1/models")
        if status is not None and 200 <= status < 300 and _finish_start(server["id"], _ready_patch(server), True):
            emit_event("server.ready", server)
            promoted.append(server["id"])
    return promoted


def parse_props(props: dict[str, Any]) -> dict[str, Any]:
    """Capabilities reported by llama-server's GET /props."""
    settings = props.get("default_generation_settings") or {}
    slot_ctx = settings.get("n_ctx")
    total_slots = props.get("total_slots")
    modalities = props.get("modalities") or {}
    template_caps = props.get("chat_template_caps")
    if isinstance(template_caps, dict) and template_caps:
        # Both are needed for a tool round trip (render tools, read calls back).
        tools = bool(template_caps.get("supports_tools") and template_caps.get("supports_tool_calls"))
    else:
        # Builds older than chat_template_caps: the template itself is the only hint.
        tools = "tools" in str(props.get("chat_template") or "")
    caps: dict[str, Any] = {
        "slot_ctx": int(slot_ctx) if isinstance(slot_ctx, int) and slot_ctx > 0 else None,
        "total_slots": int(total_slots) if isinstance(total_slots, int) and total_slots > 0 else None,
        "input_modalities": ["text"] + [name for key, name in _PROPS_MODALITIES if modalities.get(key) is True],
        "tools": tools,
    }
    if props.get("build_info"):
        caps["build_info"] = str(props["build_info"])
    return caps


def probe_capabilities(host: str, port: int, timeout: float = 3) -> dict[str, Any] | None:
    """Read /props from a ready llama-server; None if it has no such endpoint."""
    try:
        with urllib.request.urlopen(f"{http_base(host, port)}/props", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    return parse_props(payload) if isinstance(payload, dict) else None


def _capability_warnings(caps: dict[str, Any], requested_ctx: Any) -> list[str]:
    slot_ctx = caps.get("slot_ctx")
    try:
        requested = int(requested_ctx)
    except (TypeError, ValueError):
        return []
    if slot_ctx and requested > slot_ctx:
        slots = caps.get("total_slots")
        split = f" across {slots} parallel slots" if slots and slots > 1 else ""
        return [
            f"Requested context {requested} but each request is limited to {slot_ctx} tokens{split}. "
            "Lower --parallel or use a unified KV cache to give one request the full context."
        ]
    return []


def _profile_by_mode(mode: str, project_root: str | Path | None, model_dirs: list[str | Path] | None) -> ResolvedProfile | None:
    for profile in resolve_profiles(project_root=project_root, model_dirs=model_dirs, include_auto=True):
        if profile.mode == mode:
            return profile
    return None


def prepare_launch_command(
    mode: str,
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    overrides: dict[str, Any] | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve() if project_root else find_project_root()
    app_config = config or AppConfig.load()
    resolved = _profile_by_mode(mode, root, model_dirs)
    if not resolved:
        return {"success": False, "error": f"Unknown profile mode: {mode}"}
    if not resolved.launchable or not resolved.model:
        return {
            "success": False,
            "error": "Profile is not launchable.",
            "profile": resolved.to_dict(),
        }

    params, preset_warnings = layer_sampling_preset(dict(resolved.params), overrides)
    projector, projector_warnings = resolve_projector(resolved.model, params)
    if projector:
        params["mmproj"] = projector
    preset_warnings = preset_warnings + projector_warnings
    params.setdefault("host", app_config.default_host)
    params.setdefault("port", app_config.default_port)

    runtime = str(params.get("runtime") or "llama.cpp").strip() or "llama.cpp"
    if runtime == "vllm.cpp":
        return _prepare_vllm_cpp(resolved, params, app_config, preset_warnings)
    if runtime == "mlc-llm":
        return _prepare_mlc_llm(resolved, params, app_config, preset_warnings)
    if runtime == "koboldcpp":
        return _prepare_koboldcpp(resolved, params, app_config, preset_warnings)
    if runtime != "llama.cpp":
        env = detect_runtime(runtime, root, config=app_config)
        if env is None:
            return {"success": False, "error": f"Unknown runtime: {runtime}"}
        # Report a clear error for runtimes that aren't wired into the launch
        # path instead of silently starting llama.cpp.
        return {
            "success": False,
            "error": (
                f"{env.name} is selected but cannot be launched from here yet — "
                f"only {', '.join(LAUNCHABLE_RUNTIMES)} can be started. Switch the "
                "profile's runtime to one of those to launch it."
            ),
            "environment": env.to_dict(),
            "profile": resolved.to_dict(),
        }

    llama = detect_llama_cpp(root, config=app_config)
    if not llama.binary_path:
        return {"success": False, "error": "llama-server was not found.", "environment": llama.to_dict()}

    command = build_llama_server_args(
        llama.binary_path,
        resolved.model["path"],
        params,
        extra_args=app_config.extra_llama_args,
        flags=supported_flags(llama.binary_path),
    )
    warnings = resolved.warnings + preset_warnings + command.warnings
    return {
        "success": True,
        "runtime": "llama.cpp",
        "profile": resolved.to_dict(),
        "environment": llama.to_dict(),
        "command": command.to_dict(),
        "params": params,
        "request_defaults": request_defaults(params),
        "capabilities": profile_capabilities(resolved.model, params, probe=True),
        "warnings": warnings,
    }


def _prepare_vllm_cpp(
    resolved: ResolvedProfile, params: dict[str, Any], app_config: AppConfig, preset_warnings: list[str] | None = None
) -> dict[str, Any]:
    env = detect_vllm_cpp(config=app_config)
    if not env.binary_path:
        return {"success": False, "error": "vllm-server (vllm.cpp) was not found.", "environment": env.to_dict()}
    command = build_vllm_cpp_server_args(
        env.binary_path,
        resolved.model["path"],
        params,
        extra_args=app_config.extra_vllm_cpp_args,
    )
    return {
        "success": True,
        "runtime": "vllm.cpp",
        "profile": resolved.to_dict(),
        "environment": env.to_dict(),
        "command": command.to_dict(),
        "params": params,
        "capabilities": profile_capabilities(resolved.model, params, probe=True),
        "warnings": resolved.warnings + (preset_warnings or []) + command.warnings,
    }


def _prepare_koboldcpp(
    resolved: ResolvedProfile, params: dict[str, Any], app_config: AppConfig, preset_warnings: list[str] | None = None
) -> dict[str, Any]:
    env = detect_koboldcpp(config=app_config)
    invocation = env.details.get("invocation")
    if not invocation:
        return {"success": False, "error": "KoboldCpp was not found.", "environment": env.to_dict()}
    command = build_koboldcpp_args(
        invocation,
        resolved.model["path"],
        params,
        extra_args=app_config.extra_koboldcpp_args,
    )
    return {
        "success": True,
        "runtime": "koboldcpp",
        "profile": resolved.to_dict(),
        "environment": env.to_dict(),
        "command": command.to_dict(),
        "params": params,
        "warnings": resolved.warnings + (preset_warnings or []) + command.warnings,
    }


def _prepare_mlc_llm(
    resolved: ResolvedProfile, params: dict[str, Any], app_config: AppConfig, preset_warnings: list[str] | None = None
) -> dict[str, Any]:
    env = detect_mlc_llm(config=app_config)
    invocation = env.details.get("invocation")
    if not invocation:
        return {"success": False, "error": "MLC LLM (mlc_llm) was not found.", "environment": env.to_dict()}
    command = build_mlc_llm_serve_args(
        invocation,
        resolved.model["path"],
        params,
        extra_args=app_config.extra_mlc_llm_args,
    )
    return {
        "success": True,
        "runtime": "mlc-llm",
        "profile": resolved.to_dict(),
        "environment": env.to_dict(),
        "command": command.to_dict(),
        "params": params,
        "capabilities": profile_capabilities(resolved.model, params, probe=True),
        "warnings": resolved.warnings + (preset_warnings or []) + command.warnings,
    }


def _vram_plan(prepared: dict[str, Any], exclude: set[str]) -> dict[str, Any]:
    """How the prepared launch fits next to the tracked servers (see gpu_budget)."""

    model = (prepared.get("profile") or {}).get("model")
    need = estimate_server_vram_mib(prepared.get("params") or {}, model)
    hardware = detect_system_hardware()
    return plan_start(need, hardware, list_servers(), live_free=live_free_mib(hardware), exclude=exclude,
                      busy=busy_servers())


def plan_launch(
    mode: str,
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Would starting ``mode`` now fit in GPU memory? Changes nothing."""

    prepared = prepare_launch_command(mode, project_root, model_dirs, overrides)
    if not prepared.get("success"):
        return prepared
    if prepared.get("runtime", "llama.cpp") != "llama.cpp":
        return {"success": True, "vram_plan": {"status": "unknown", "message": "Only llama.cpp launches are checked."}}
    same_mode = {str(s.get("id")) for s in list_servers() if s.get("mode") == mode}
    return {"success": True, "vram_plan": _vram_plan(prepared, same_mode)}


def start_profile(
    mode: str,
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    overrides: dict[str, Any] | None = None,
    stop_existing: bool = False,
    wait_ready: bool = True,
    ready_timeout_seconds: int | None = None,
    *,
    release_conflicts: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Start ``mode``'s server.

    If it would fit in GPU memory on its own but not next to the servers
    already running, it is refused (``AppConfig.concurrent_vram_check``) unless
    ``release_conflicts`` releases those servers first or ``force`` starts it
    anyway.
    """

    prepared = prepare_launch_command(mode, project_root, model_dirs, overrides)
    if not prepared.get("success"):
        return prepared
    if ready_timeout_seconds is None:
        ready_timeout_seconds = READY_TIMEOUT_SECONDS.get(prepared.get("runtime") or "llama.cpp", DEFAULT_READY_TIMEOUT_SECONDS)

    # Held from the "already running?" check until the new server is recorded,
    # so two Start requests (double-click, tray + browser, CLI + daemon) can't
    # both pass the check and launch two servers on one port.
    with launch_lock():
        existing = _find_server(mode=mode)
        if existing and existing.get("running") and not stop_existing:
            return {
                "success": False,
                "error": f"Profile '{mode}' already has a tracked running server.",
                "server": existing,
            }

        vram_plan: dict[str, Any] | None = None
        to_release: list[str] = []
        check_mode = str(AppConfig.load().concurrent_vram_check or "block").lower()
        if check_mode != "off" and prepared.get("runtime", "llama.cpp") == "llama.cpp":
            # A server of this mode that stop_existing replaces frees its memory first.
            replaced = {str(s.get("id")) for s in list_servers() if s.get("mode") == mode} if stop_existing else set()
            vram_plan = _vram_plan(prepared, replaced)
            status = vram_plan.get("status")
            if status == "busy" and not force and check_mode == "block":
                return {
                    "success": False,
                    "error": vram_plan["message"],
                    "reason": "vram_busy",
                    "vram_plan": vram_plan,
                }
            if status == "conflict" and not force:
                if release_conflicts:
                    # Requests may have arrived since the plan was made; check
                    # every server before releasing any of them.
                    now_busy = busy_servers()
                    serving = [release_id for release_id in vram_plan["release"] if now_busy.get(release_id)]
                    if serving:
                        return {
                            "success": False,
                            "error": f"Not releasing {', '.join(serving)}: requests just started on it. Try again shortly.",
                            "reason": "vram_busy",
                            "vram_plan": vram_plan,
                        }
                    # Released below, once every check that can still refuse
                    # this start has passed, so a refused start stops nothing.
                    to_release = list(vram_plan["release"])
                elif check_mode == "block":
                    return {
                        "success": False,
                        "error": vram_plan["message"],
                        "reason": "vram_conflict",
                        "vram_plan": vram_plan,
                    }
            if status in ("tight", "too_big") or (status in ("conflict", "busy") and (force or check_mode == "warn")):
                prepared["warnings"] = list(prepared.get("warnings") or []) + [vram_plan["message"]]
            prepared["warnings"] = list(prepared.get("warnings") or []) + list(vram_plan.get("warnings") or [])

        params = prepared["params"]
        host, port = str(params.get("host", "127.0.0.1")), int(params.get("port", 8080))
        # Servers stopped or released below free their ports first.
        leaving = set(to_release) | ({str(existing.get("id"))} if existing and existing.get("running") else set())
        staying = [s for s in list_servers() if s.get("running") and str(s.get("id")) not in leaving]
        clash = next((s for s in staying if _same_listener(s, host, port)), None)
        if clash and _port_is_a_default(prepared, overrides):
            # Not saved in the server's overrides: a later Restore gets the usual port if it is free.
            free = _next_free_port(host, port, staying)
            moved = prepare_launch_command(mode, project_root, model_dirs, {**(overrides or {}), "port": free}) if free else {}
            if moved.get("success"):
                prepared = {**moved, "warnings": prepared["warnings"]}
                params, port, clash = prepared["params"], int(free), None
        if clash:
            return {
                "success": False,
                "error": f"Port {port} is already used by tracked server '{clash.get('mode') or clash.get('id')}'.",
                "server": clash,
            }

        if to_release:
            # Checked again right before releasing: a request may have started
            # on one of them since the check above.
            now_busy = busy_servers()
            serving = [release_id for release_id in to_release if now_busy.get(release_id)]
            if serving:
                return {
                    "success": False,
                    "error": f"Not releasing {', '.join(serving)}: requests just started on it. Try again shortly.",
                    "reason": "vram_busy",
                    "vram_plan": vram_plan,
                }
        for release_id in to_release:
            released = release_gpu(server_id=release_id)
            if not released.get("success"):
                return {
                    "success": False,
                    "error": f"Could not release {release_id} to make room: {released.get('error')}",
                    "vram_plan": vram_plan,
                }
        if to_release and vram_plan is not None:
            vram_plan["released"] = to_release
        if existing and existing.get("running"):
            stop_result = stop_server(mode=mode)
            if not stop_result.get("success"):
                return {"success": False, "error": "Could not stop existing tracked server.", "stop_result": stop_result}

        command = LaunchCommand(
            argv=prepared["command"]["argv"],
            cwd=prepared["command"]["cwd"],
            warnings=prepared["command"].get("warnings", []),
        )
        mode_slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in mode).strip("-") or "server"
        # One pair of log files per launch, so a restart doesn't wipe the logs of
        # the run before it; trim_server_history deletes them with their record.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        stdout_path = log_dir() / f"{mode_slug}-{stamp}-stdout.log"
        stderr_path = log_dir() / f"{mode_slug}-{stamp}-stderr.log"
        stdout_handle = stdout_path.open("w", encoding="utf-8", errors="replace")
        stderr_handle = stderr_path.open("w", encoding="utf-8", errors="replace")
        try:
            proc = subprocess.Popen(
                command.argv,
                cwd=command.cwd,
                stdout=stdout_handle,
                stderr=stderr_handle,
                stdin=subprocess.DEVNULL,
                shell=False,
                # Detach so the managed server outlives the control center: a
                # terminal/process-group signal (Ctrl-C, systemd stop) to us must
                # not take down the servers we track in state. setsid on POSIX,
                # ignored on Windows (CREATE_NO_WINDOW already detaches the console).
                start_new_session=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            stdout_handle.close()
            stderr_handle.close()
            emit_event("server.start_failed", profile=mode, runtime=prepared.get("runtime") or "llama.cpp", reason=str(exc))
            return {"success": False, "error": str(exc), "prepared": prepared}
        finally:
            stdout_handle.close()
            stderr_handle.close()

        # The launch stamp keeps ids unique when the OS reuses a PID, so a new
        # server never overwrites an older record that is kept as history.
        server_id = f"{mode}-{proc.pid}-{stamp}"
        server = {
            "id": server_id,
            "mode": mode,
            "runtime": prepared.get("runtime") or "llama.cpp",
            "pid": proc.pid,
            # Start time of this process, so a later process reusing the PID is
            # never mistaken for it (and never stopped or paused by us).
            "pid_identity": process_identity(proc.pid),
            "status": "starting",
            "running": True,
            "host": host,
            "port": port,
            "model_path": prepared["profile"]["model"]["path"] if prepared["profile"].get("model") else None,
            "command_line": command.command_line,
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "started_at": _now(),
            "warnings": prepared.get("warnings", []),
            # What Release GPU / Restart need to bring this server back as it was.
            "overrides": dict(overrides or {}),
            "ctx_size": params.get("ctx_size"),
            # None falls back to AppConfig.idle_release_seconds (see idle.py).
            "idle_release_seconds": params.get("idle_release_seconds"),
            # Sampling/template defaults baked into the launch flags; requests may override them.
            "request_defaults": prepared.get("request_defaults"),
            # What gpu_budget counts for this server when the next one starts.
            "estimated_vram_mib": (vram_plan or {}).get("need_mib"),
            # What the model can do; /props refines it once the server is ready.
            "capabilities": prepared.get("capabilities"),
        }
        _upsert_server(server)
        emit_event("server.started", server, model_path=server["model_path"], context_size=server["ctx_size"])
    app_config = AppConfig.load()
    trim_server_history(app_config.server_history_limit)

    if wait_ready:
        launched = time.monotonic()
        ready = wait_until_ready(server["host"], server["port"], proc.pid, ready_timeout_seconds)
        waited = round(time.monotonic() - launched, 3)
        patch = _ready_patch(server) if ready else {
            "status": "startup_timeout", "running": pid_is_running(proc.pid), "ready_at": None,
        }
        if not _finish_start(server_id, patch, ready):
            return {
                "success": False,
                "error": f"'{mode}' was stopped or released before it finished loading.",
                "reason": "stopped",
                "server": _find_server(server_id),
            }
        if ready:
            emit_event("server.ready", server, startup_seconds=waited)
        else:
            emit_event("server.start_failed", server, reason="startup_timeout", waited_seconds=waited)
        if not ready:
            return {
                "success": False,
                "error": "Server process started but did not become ready before timeout.",
                "server": _find_server(server_id),
                "stderr_tail": tail_file(stderr_path),
            }

    return {"success": True, "server": _find_server(server_id), "prepared": prepared, "vram_plan": vram_plan}


def release_gpu(server_id: str | None = None, mode: str | None = None) -> dict[str, Any]:
    """Stop a server to free its GPU memory, keeping what Restore needs to start it again."""

    server = _find_server(server_id, mode)
    if not server:
        return {"success": False, "error": "No tracked server matched the request."}
    if server.get("status") in (PARKED, RESTORING):
        return {"success": False, "error": "Server is already released.", "server": server}
    stopped = stop_server(server_id=server["id"])
    if not stopped.get("success"):
        return {"success": False, "error": stopped.get("message") or "Could not stop server.", "server": stopped.get("server")}
    parked = {
        **{k: v for k, v in server.items() if k != "running"},
        "pid": None,
        "pid_identity": None,
        "status": PARKED,
        "suspended": False,
        "parked_at": _now(),
        "restart": {"mode": server.get("mode"), "overrides": dict(server.get("overrides") or {})},
    }
    # Written whole: stop_server may already have pruned the stopped record.
    _upsert_server(parked)
    emit_event("server.released", server)
    return {
        "success": True,
        "message": f"Released GPU: stopped {server.get('mode')}. Restore starts it again.",
        "server": _find_server(server["id"]),
    }


def set_idle_release(server_id: str, seconds: int | None) -> dict[str, Any]:
    """Set (or with None, clear back to the config default) a server's idle release window.

    The value is also kept in the server's overrides, so a Restore or Restart
    carries it over.
    """

    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 0):
        return {"success": False, "error": "seconds must be a non-negative integer or null."}
    found: dict[str, Any] = {}

    def change(state: dict[str, Any]) -> bool:
        for record in state["servers"]:
            if record.get("id") == server_id:
                overrides = dict(record.get("overrides") or {})
                if seconds is None:
                    overrides.pop("idle_release_seconds", None)
                else:
                    overrides["idle_release_seconds"] = seconds
                record["overrides"] = overrides
                record["idle_release_seconds"] = seconds
                restart = record.get("restart")
                if isinstance(restart, dict):
                    restart["overrides"] = dict(overrides)
                found.update(record)
                return True
        return False

    _mutate_state(change)
    if not found:
        return {"success": False, "error": "No tracked server matched the request."}
    label = "the default" if seconds is None else ("off" if seconds == 0 else f"{seconds}s idle")
    return {"success": True, "message": f"Auto-release set to {label}.", "server": _find_server(server_id)}


def restore_server(
    server_id: str,
    overrides: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    *,
    release_conflicts: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Start a parked server again from its saved spec, optionally with changed overrides.

    ``release_conflicts`` and ``force`` are passed to start_profile's GPU memory check.
    """

    claimed: dict[str, Any] = {}

    def claim(state: dict[str, Any]) -> bool:
        for record in state["servers"]:
            if record.get("id") == server_id and record.get("status") == PARKED:
                record["status"] = RESTORING
                record["restoring_by"] = {"pid": os.getpid(), "identity": process_identity(os.getpid())}
                claimed.update(record)
                return True
        return False

    # Claiming under the state lock means a double-click can't start two copies.
    _mutate_state(claim)
    if not claimed:
        return {"success": False, "error": "No parked server matched the request."}
    spec = claimed.get("restart") or {}
    merged = {**(spec.get("overrides") or {}), **(overrides or {})}
    try:
        result = start_profile(
            str(spec.get("mode") or claimed.get("mode") or ""),
            project_root=project_root,
            model_dirs=model_dirs,
            overrides=merged or None,
            release_conflicts=release_conflicts,
            force=force,
        )
    except BaseException:
        _update_server(server_id, {"status": PARKED, "restoring_by": None})
        raise
    started = result.get("server") or {}
    if result.get("success") or started.get("running") or started.get("status") == PARKED:
        # A server is up (even if it missed the readiness deadline), or was released
        # again while loading and has a parked record of its own; this one is spent.
        _remove_server(server_id)
        emit_event("server.restored", claimed, new_server_id=started.get("id"))
    else:
        _update_server(server_id, {"status": PARKED, "restoring_by": None})
    return result


def restart_server(
    server_id: str,
    overrides: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
    model_dirs: list[str | Path] | None = None,
    *,
    release_conflicts: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Reload & restart: stop, then start the same profile with optional changed overrides.

    If the new start fails the server stays parked, so Restore can retry.
    """

    server = _find_server(server_id)
    if not server:
        return {"success": False, "error": "No tracked server matched the request."}
    if server.get("status") != PARKED:
        released = release_gpu(server_id=server_id)
        if not released.get("success"):
            return released
    return restore_server(
        server_id, overrides, project_root=project_root, model_dirs=model_dirs,
        release_conflicts=release_conflicts, force=force,
    )


def server_log_paths(server_id: str) -> dict[str, str] | None:
    """A tracked server's log files by stream name, or None if it is not tracked."""
    server = _find_server(server_id)
    if not server:
        return None
    return {name: str(server[key]) for name, key in (("stderr", "stderr_log"), ("stdout", "stdout_log")) if server.get(key)}


def server_logs(server_id: str, lines: int = 200) -> dict[str, Any]:
    server = _find_server(server_id)
    if not server:
        return {"success": False, "error": f"Unknown tracked server: {server_id}"}
    return {
        "success": True,
        "server": server,
        "stdout": tail_file(server.get("stdout_log"), lines),
        "stderr": tail_file(server.get("stderr_log"), lines),
    }
