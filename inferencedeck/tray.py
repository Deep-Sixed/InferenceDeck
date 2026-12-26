"""InferenceDeck system tray: the state, actions and API client behind every tray.

``inferencedeck-tray`` draws it with pystray on Windows and macOS (a GUI program
on Windows, so no console window) and with GTK/AppIndicator on Linux
(tray_gtk.py). The menu itself is defined once, in tray_menu.py, so a feature
added there appears in every tray.

Like every InferenceDeck frontend, the tray holds no inference logic: it talks
to the ``inferencedeck-web`` process, and starts it (hidden) if it isn't
running yet.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import quote, urlparse

from .auth import LOOPBACK_HOSTS, token_from_environment
from .config import AppConfig, _config_path
from .paths import cache_dir, is_windows
from .proc import NO_WINDOW, run as run_hidden
from .tailscale import is_tailnet_url, status as tailscale_status

BASE_URL = os.environ.get("INFERENCEDECK_URL", "http://127.0.0.1:8716").rstrip("/")
GATEWAY_URL = os.environ.get("INFERENCEDECK_GATEWAY_URL", "http://127.0.0.1:8717").rstrip("/")
POLL_SECONDS = 5
# Profiles, hardware, runtimes and the fleet are detected with subprocesses and
# directory scans, so they load once a minute and after actions, not every poll.
DETAIL_SECONDS = 60
# After a 401 the tray polls less and less often (60 s doubling to 10 min), so a
# stale token makes at most 3 failed attempts in the server's 5-minute window and
# never trips the lockout that would also block the browser on this machine.
AUTH_RETRY_SECONDS = 60
AUTH_RETRY_MAX_SECONDS = 600
CONTEXT_PRESETS = (8192, 16384, 32768, 65536, 131072)
# Server-side waits: start waits for the model to load (up to 600 s for
# MLC LLM, see server_manager.READY_TIMEOUT_SECONDS) after finding the runtime
# and launching it; stop allows 5 s for a clean exit plus 3 s after a forced
# kill; restart does both. Each client timeout is the server's longest wait
# plus a minute of headroom, so the tray never gives up on a start that is
# still going to succeed.
START_TIMEOUT_SECONDS = 660
STOP_TIMEOUT_SECONDS = 20
TIMEOUTS = {
    "start": START_TIMEOUT_SECONDS,
    "restore": START_TIMEOUT_SECONDS,
    "restart": STOP_TIMEOUT_SECONDS + START_TIMEOUT_SECONDS,
    "stop": STOP_TIMEOUT_SECONDS,
    "release": STOP_TIMEOUT_SECONDS,
}
# A switch first waits (up to 120 s server-side) for running gateway requests.
SWITCH_TIMEOUT_SECONDS = 120 + STOP_TIMEOUT_SECONDS + TIMEOUTS["restart"]
# A benchmark may start the model first, then generates for up to a few minutes.
BENCHMARK_TIMEOUT_SECONDS = START_TIMEOUT_SECONDS + 600
FIT_TIMEOUT_SECONDS = 300
DETAIL_TIMEOUT_SECONDS = 30
# Update checks detect every runtime and may ask GitHub about each one (the
# server caches answers for an hour), so they run at startup and hourly, off
# the 5 s status poll, with room for several slow GitHub calls.
UPDATE_CHECK_SECONDS = 3600
UPDATE_TIMEOUT_SECONDS = 120


class ApiError(Exception):
    """A failed API call, carrying the API's own error message."""

    def __init__(self, message: str, status: int | None = None, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.payload = payload or {}


def configured_token() -> str:
    """The token from the environment or token file; read per request so a rotated file is picked up."""
    try:
        return token_from_environment()
    except RuntimeError:  # unreadable token file: send no token, get a clear 401
        return ""


class ApiClient:
    def __init__(self, base_url: str = BASE_URL, token: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        # None: use INFERENCEDECK_TOKEN / INFERENCEDECK_TOKEN_FILE, like the server.
        self.token = token

    def request(self, path: str, body: dict[str, Any] | None = None, timeout: float = 5) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        token = self.token if self.token is not None else configured_token()
        if token:
            headers["X-Auth-Token"] = token
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read().decode("utf-8"))
                message = payload.get("error") or payload.get("message")
            except (ValueError, OSError, AttributeError):
                payload, message = {}, None
            raise ApiError(message or f"HTTP {exc.code}", status=exc.code, payload=payload) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ApiError(f"InferenceDeck is not reachable at {self.base_url} ({exc})") from None

    def healthy(self) -> bool:
        try:
            return bool(self.request("/healthz", timeout=2).get("ok"))
        except ApiError:
            return False

    def status(self) -> dict[str, Any]:
        return self.request("/api/status")

    def profiles(self) -> list[dict[str, Any]]:
        return self.request("/api/profiles").get("profiles", [])

    def remotes(self) -> list[dict[str, Any]]:
        return self.request("/api/remotes").get("endpoints", [])

    def detail(self, path: str) -> dict[str, Any]:
        return self.request(path, timeout=DETAIL_TIMEOUT_SECONDS)

    def telemetry(self) -> dict[str, Any]:
        return self.request("/api/telemetry")

    def start(self, mode: str, **options: Any) -> dict[str, Any]:
        """``options``: overrides, release_conflicts, force (see POST /api/start)."""
        return self.request("/api/start", {"mode": mode, **options}, timeout=TIMEOUTS["start"])

    def switch(self, mode: str) -> dict[str, Any]:
        return self.request("/api/switch", {"mode": mode, "exclusive": True}, timeout=SWITCH_TIMEOUT_SECONDS)

    def plan(self, mode: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        body = {"mode": mode, **({"overrides": overrides} if overrides else {})}
        return self.request("/api/plan", body, timeout=DETAIL_TIMEOUT_SECONDS)

    def idle(self, server_id: str, seconds: int | None) -> dict[str, Any]:
        return self.request("/api/idle", {"server_id": server_id, "seconds": seconds})

    def fit(self, mode: str) -> dict[str, Any]:
        return self.request("/api/fit", {"mode": mode}, timeout=FIT_TIMEOUT_SECONDS)

    def benchmark(self, mode: str) -> dict[str, Any]:
        return self.request("/api/benchmark", {"mode": mode}, timeout=BENCHMARK_TIMEOUT_SECONDS)

    def set_runtime(self, runtime: str) -> dict[str, Any]:
        return self.request("/api/runtime", {"runtime": runtime}, timeout=DETAIL_TIMEOUT_SECONDS)

    def placement(self, profile: str) -> dict[str, Any]:
        return self.detail(f"/api/fleet/placement?profile={quote(profile, safe='')}")

    def action(self, action: str, server_id: str, ctx_size: int | None = None, **options: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"server_id": server_id, **options}
        if ctx_size is not None:
            body["ctx_size"] = ctx_size
        return self.request(f"/api/{action}", body, timeout=TIMEOUTS.get(action, 5))

    def remote(self, action: str, name: str = "") -> dict[str, Any]:
        return self.request("/api/remote", {"action": action, "name": name})

    def updates(self, refresh: bool = False) -> dict[str, Any]:
        # A refresh (skip the server's cache and ask GitHub) is a POST.
        return self.request("/api/updates", {} if refresh else None, timeout=UPDATE_TIMEOUT_SECONDS)


def is_parked(server: dict[str, Any]) -> bool:
    # Released to free VRAM: no process, but Restore can start it again.
    return server.get("status") in ("parked", "restoring")


@dataclass
class TrayState:
    servers: list[dict[str, Any]] = field(default_factory=list)
    profiles: list[dict[str, Any]] = field(default_factory=list)
    remotes: list[dict[str, Any]] = field(default_factory=list)
    remote_active: dict[str, Any] | None = None
    error: str | None = None
    unauthorized: bool = False
    idle_default: int = 0
    config_rejected: list[dict[str, Any]] = field(default_factory=list)

    @property
    def others(self) -> list[dict[str, Any]]:
        """Running or released servers besides the active one."""
        active = self.active
        return [s for s in self.servers if s is not active and (s.get("running") or is_parked(s))]

    @property
    def active(self) -> dict[str, Any] | None:
        running = [s for s in self.servers if s.get("running")]
        parked = [s for s in self.servers if is_parked(s)]
        return (running or parked or [None])[0]

    @property
    def alive(self) -> bool:
        return bool(self.active and self.active.get("running"))

    @property
    def paused(self) -> bool:
        return self.alive and bool(self.active.get("suspended"))  # type: ignore[union-attr]

    @property
    def live(self) -> bool:
        return self.alive and not self.paused

    @property
    def parked(self) -> bool:
        return bool(self.active and is_parked(self.active))

    @property
    def ctx_size(self) -> int:
        return int((self.active or {}).get("ctx_size") or 0)

    @property
    def kind(self) -> str:
        """Icon colour: error, running, paused or idle."""
        if self.error:
            return "error"
        if self.live:
            return "running"
        if self.paused:
            return "paused"
        return "idle"

    def status_text(self) -> str:
        if self.unauthorized:
            return "Not signed in - check INFERENCEDECK_TOKEN or INFERENCEDECK_TOKEN_FILE"
        if self.error:
            return "InferenceDeck unavailable"
        server = self.active
        if server:
            state = "Released (GPU free)" if self.parked else "Paused" if self.paused else "Running"
            model = os.path.basename(str(server.get("model_path") or server.get("mode") or "server"))
            port = f" on :{server['port']}" if server.get("port") and not self.parked else ""
            return f"{state} — {model}{port}"
        if self.remote_active:
            return f"Remote active — {self.remote_active.get('display_name') or self.remote_active.get('name')}"
        return "Stopped — no tracked server"


def available_updates(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [u for u in (payload or {}).get("updates") or [] if u.get("update_available")]


def updates_label(payload: dict[str, Any] | None, error: str | None = None) -> str:
    """The "Runtime updates" menu entry: how many runtimes have a newer release."""
    if error:
        return "Runtime updates: check failed"
    if payload is None:
        return "Runtime updates: checking…"
    count = len(available_updates(payload))
    if count:
        return f"Runtime updates: {count} available"
    return "Runtime updates: up to date" if payload.get("updates") else "Runtime updates: nothing to check"


def update_entry_label(update: dict[str, Any]) -> str:
    return f"{update.get('runtime_name')} {update.get('current_version')} → {update.get('latest_version')}"


def release_url(update: dict[str, Any]) -> str | None:
    # Only ever open GitHub release pages from the tray.
    url = str(update.get("release_url") or "")
    return url if url.startswith("https://github.com/") else None


def server_name(server: dict[str, Any]) -> str:
    return os.path.basename(str(server.get("model_path") or server.get("mode") or "server"))


def is_local_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() in LOOPBACK_HOSTS


def chat_url(server: dict[str, Any] | None, base_url: str) -> str | None:
    """The running server's own chat page (llama.cpp and KoboldCpp serve one), if this machine can open it."""
    if not server or not server.get("running") or server.get("suspended") or not server.get("port"):
        return None
    if (server.get("runtime") or "llama.cpp") not in ("llama.cpp", "koboldcpp"):
        return None
    host = str(server.get("host") or "127.0.0.1")
    if host in ("0.0.0.0", "::"):  # every interface: reach it the way the API is reached
        host = urlparse(base_url).hostname or "127.0.0.1"
    elif host.lower() in LOOPBACK_HOSTS and not is_local_url(base_url):
        return None
    return f"http://{f'[{host}]' if ':' in host else host}:{server['port']}/"


def last_server(state: TrayState) -> dict[str, Any] | None:
    """The newest server record that loaded successfully and whose profile can still start."""
    modes = {p.get("mode") for p in state.profiles if p.get("launchable")}
    past = [s for s in state.servers if s.get("mode") in modes and s.get("ready_at")]
    return max(past, key=lambda s: str(s.get("started_at") or ""), default=None)


def fetch_state(api: ApiClient, profiles: list[dict[str, Any]] | None = None) -> TrayState:
    """Current state; pass ``profiles`` to reuse a recent list instead of having the server rescan."""
    try:
        status = api.status()
        return TrayState(
            servers=list(status.get("servers") or []),
            profiles=api.profiles() if profiles is None else profiles,
            remotes=api.remotes(),
            remote_active=status.get("remote_active"),
            idle_default=int(status.get("idle_release_default_seconds") or 0),
            config_rejected=list(status.get("config_rejected") or []),
        )
    except ApiError as exc:
        return TrayState(error=str(exc), unauthorized=exc.status == 401)


def next_poll_delay(state: TrayState, auth_delay: float) -> tuple[float, float]:
    """(seconds until the next poll, auth back-off to carry to the one after)."""
    if not state.unauthorized:
        return POLL_SECONDS, 0
    delay = min(auth_delay * 2, AUTH_RETRY_MAX_SECONDS) if auth_delay else AUTH_RETRY_SECONDS
    return delay, delay


@dataclass
class Offer:
    """A launch that needs a decision: shown at the top of the menu until answered."""

    title: str
    message: str
    choices: list[tuple[str, Callable[[], None]]]


# Loaded into TrayController.details, by name.
DETAIL_PATHS = {
    "tailscale": "/api/tailscale",
    "runtime": "/api/runtime",
    "fleet": "/api/fleet",
    "hardware": "/api/hardware",
    "config": "/api/config/check",
    "benchmarks": "/api/benchmarks",
    "sampling": "/api/sampling",
}


class TrayController:
    """Menu actions and state, independent of the tray toolkit."""

    def __init__(
        self,
        api: ApiClient,
        notify: Callable[[str], None],
        on_change: Callable[[], None] = lambda: None,
        background: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self.api = api
        self.notify = notify
        self.on_change = on_change
        self.background = background or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self.state = TrayState(error="connecting")
        # Kept apart from state: status polls every 5 s, update checks hourly.
        self.updates: dict[str, Any] | None = None
        self.updates_error: str | None = None
        self._last_update_check = 0.0
        self.base_url = str(getattr(api, "base_url", BASE_URL))
        self.gpus: list[dict[str, Any]] = []
        self.details: dict[str, dict[str, Any]] = {}
        self.offer: Offer | None = None
        self.gateway_running = False
        self.gateway_process: subprocess.Popen | None = None
        self._details_at: float | None = None

    @property
    def local(self) -> bool:
        """The API runs on this machine, so its files and gateway are ours to open and start."""
        return is_local_url(self.base_url)

    def refresh(self, details: bool = False) -> None:
        now = time.monotonic()
        due = details or self._details_at is None or now >= self._details_at + DETAIL_SECONDS
        # An empty list is asked for again each time, so a first model shows up at once.
        self.state = fetch_state(self.api, None if due else self.state.profiles or None)
        if self.state.error:
            self._details_at = None  # load them again once it answers
            self.gpus = []
            if not self.state.unauthorized and is_tailnet_url(self.base_url):
                self.details["tailscale"] = tailscale_status()  # the API can't tell us
            self.on_change()
            return
        try:
            self.gpus = list(self.api.telemetry().get("gpus") or [])
        except ApiError:
            self.gpus = []
        self.gateway_running = self.local and ApiClient(GATEWAY_URL, token="").healthy()
        self.on_change()
        if due:
            self._details_at = now
            for name, path in DETAIL_PATHS.items():
                try:
                    self.details[name] = self.api.detail(path)
                except ApiError:  # one missing panel must not hide the others
                    self.details.pop(name, None)
            self.on_change()

    def tailscale_problem(self) -> str | None:
        """Why remote machines are out of reach, or None when Tailscale is up (or its state isn't known)."""
        found = self.details.get("tailscale") or {}
        return str(found.get("message")) if found.get("connected") is False else None

    def _run(self, call: Callable[..., dict[str, Any]], *args: Any) -> None:
        # Lifecycle calls block for seconds (start waits for the model to load),
        # so they never run on the tray's UI thread.
        def work() -> None:
            try:
                result = call(*args)
                if not result.get("success", True):
                    self.notify(result.get("error") or result.get("message") or "Request failed")
            except ApiError as exc:
                self.notify(str(exc))
            self.refresh()

        self.background(work)

    # Launches: anything that loads a model, and so may not fit on this GPU.

    def _launch(self, what: str, call: Callable[..., dict[str, Any]], *, check: str | None = None,
                overrides: dict[str, Any] | None = None, can_force: bool = True) -> None:
        """Run ``call(**options)``; when GPU memory is the problem, offer the ways round it.

        ``check`` names a profile to test first: a model too big for this GPU is
        otherwise started with only a warning, then fails or crawls.
        """
        self.offer = None

        def retry(**options: Any) -> Callable[[], None]:
            return lambda: self._launch(what, lambda **more: call(**{**options, **more}), can_force=can_force)

        def work() -> None:
            try:
                if check:
                    try:
                        plan = self.api.plan(check, overrides).get("vram_plan") or {}
                    except ApiError:
                        plan = {}  # the launch itself reports what is wrong
                    if plan.get("status") == "too_big":
                        self._ask(f"{what} is too big for this GPU", plan.get("message"),
                                  [*self._elsewhere(what), ("Start here anyway", retry())])
                        self.refresh()
                        return
                result = call()
                if not result.get("success", True):
                    self.notify(result.get("error") or result.get("message") or "Request failed")
                elif isinstance(result.get("server"), dict) and result["server"].get("running"):
                    self.notify(f"{what} is ready on port {result['server'].get('port')}.")
            except ApiError as exc:
                reason, plan = exc.payload.get("reason"), exc.payload.get("vram_plan") or {}
                if can_force and reason in ("vram_conflict", "vram_busy"):
                    choices = []
                    if reason == "vram_conflict":
                        names = [str(s.get("mode") or s.get("id")) for s in plan.get("running") or []
                                 if s.get("id") in (plan.get("release") or [])]
                        choices.append((f"Release {', '.join(names) or 'the other models'} and start",
                                        retry(release_conflicts=True)))
                    self._ask(f"{what} needs more GPU memory", str(exc),
                              [*choices, *self._elsewhere(what), ("Start anyway", retry(force=True))])
                else:
                    self.notify(str(exc))
            self.refresh()

        self.background(work)

    def _ask(self, title: str, message: Any, choices: list[tuple[str, Callable[[], None]]]) -> None:
        self.offer = Offer(title, str(message or ""), choices)
        self.notify(f"{title}. Open the tray menu to choose what to do. {self.offer.message}".strip())

    def _elsewhere(self, what: str) -> list[tuple[str, Callable[[], None]]]:
        """Your other machines that can serve a model instead; ones serving the same model come first."""
        def key(value: Any) -> str:
            return "".join(ch for ch in str(value or "").lower() if ch.isalnum())

        def same(remote: dict[str, Any]) -> bool:
            model = key(remote.get("model"))
            return bool(model) and (model in key(what) or key(what) in model)

        def use(remote: dict[str, Any]) -> Callable[[], None]:
            return lambda: self.use_remote(remote)

        found = [r for r in self.state.remotes
                 if r.get("lane") == "remote_host" and r.get("selectable") and not r.get("enabled")]
        return [(f"Use {remote_label(r)} instead", use(r)) for r in sorted(found, key=lambda r: not same(r))]

    def dismiss_offer(self) -> None:
        self.offer = None
        self.on_change()

    def start(self, mode: str, overrides: dict[str, Any] | None = None) -> None:
        """Start a profile next to whatever is running."""
        self.notify(f"Starting {mode}…")
        extra = {"overrides": overrides} if overrides else {}
        self._launch(mode, lambda **options: self.api.start(mode, **extra, **options), check=mode, overrides=overrides)

    def switch(self, mode: str) -> None:
        """Make a profile the one loaded model, like picking a model in a single-server tray."""
        loaded = any(s.get("mode") == mode and s.get("running") and not s.get("suspended") for s in self.state.servers)
        if loaded and not [s for s in self.state.servers if s.get("running") and s.get("mode") != mode]:
            return  # already the only one loaded
        self.notify(f"Switching to {mode}…")
        self._launch(mode, lambda: self.api.switch(mode), check=None if loaded else mode, can_force=False)

    def start_last(self) -> None:
        last = last_server(self.state)
        if last:
            ctx = (last.get("overrides") or {}).get("ctx_size")
            self.start(str(last["mode"]), {"ctx_size": ctx} if ctx else None)

    def act(self, action: str, ctx_size: int | None = None, server: dict[str, Any] | None = None) -> None:
        server = server or self.state.active
        if not server:
            return
        server_id = str(server.get("id"))
        if action in ("restore", "restart"):
            self._launch(str(server.get("mode") or server_id),
                         lambda **options: self.api.action(action, server_id, ctx_size, **options))
        else:
            self._run(self.api.action, action, server_id, ctx_size)

    def set_context(self, size: int, server: dict[str, Any] | None = None) -> None:
        server = server or self.state.active
        if not server:
            return
        if is_parked(server):
            self.act("restore", size, server)
        elif server.get("running") and not server.get("suspended") and int(server.get("ctx_size") or 0) != size:
            self.act("restart", size, server)

    def set_idle(self, server: dict[str, Any], seconds: int | None) -> None:
        self._run(self.api.idle, str(server.get("id")), seconds)

    def _report(self, call: Callable[[], str]) -> None:
        """Run a slow request and notify its one-line result."""
        def work() -> None:
            try:
                self.notify(call())
            except ApiError as exc:
                self.notify(str(exc))
            self.refresh(details=True)

        self.background(work)

    def fit(self, mode: str) -> None:
        self.notify(f"Checking how {mode} fits this GPU…")

        def call() -> str:
            result = self.api.fit(mode)
            if not result.get("success", True):
                return str(result.get("error") or f"Fit check failed for {mode}")
            headroom = (result.get("suggestions") or {}).get("headroom_mib")
            return f"Fit check for {mode} finished" + (f": {headroom} MiB of GPU memory to spare." if headroom is not None else ".")

        self._report(call)

    def benchmark(self, mode: str) -> None:
        self.notify(f"Benchmarking {mode}…")

        def call() -> str:
            result = self.api.benchmark(mode)
            if not result.get("success", True):
                return str(result.get("error") or f"Benchmark failed for {mode}")
            return f"{mode}: {(result.get('benchmark') or {}).get('tokens_per_second', '—')} tokens/s"

        self._report(call)

    def best_machine(self, mode: str) -> None:
        def call() -> str:
            result = self.api.placement(mode)
            ranked = result.get("candidates") or []
            if not ranked:
                return f"No machine is reachable to run {mode}."
            top = ranked[0]
            return f"{mode}: {'best on' if result.get('recommended') else 'most room on'} {top['host']} ({'; '.join(top.get('reasons') or [])})"

        self._report(call)

    def set_runtime(self, runtime: str) -> None:
        def call() -> str:
            self.api.set_runtime(runtime)
            return "llama.cpp runtime changed. Reload & restart a running model to use it."

        self._report(call)

    def start_gateway(self) -> None:
        def work() -> None:
            parsed = urlparse(GATEWAY_URL)
            self.gateway_process = spawn_service(
                "inferencedeck-gateway", "inferencedeck.gateway.server",
                ["--host", parsed.hostname or "127.0.0.1", "--port", str(parsed.port or 8717)], "gateway.log")
            up = wait_healthy(GATEWAY_URL)
            self.notify(f"Gateway ready: {GATEWAY_URL}/v1" if up else "The gateway did not start; see gateway.log.")
            self.refresh()

        self.background(work)

    def stop_gateway(self) -> None:
        # Only one this tray started: any other belongs to whoever runs it.
        if self.gateway_process:
            self.gateway_process.terminate()
            self.gateway_process = None
            self.background(self.refresh)

    def use_remote(self, remote: dict[str, Any]) -> None:
        self.offer = None
        problem = self.tailscale_problem()
        if problem and remote.get("transport") == "tailscale":
            self.notify(f"{problem} on the InferenceDeck machine, so {remote_label(remote)} can't be reached until it is.")
        self._run(self.api.remote, "enable", str(remote.get("name") or ""))

    def toggle_remote(self, remote: dict[str, Any]) -> None:
        if remote.get("enabled"):
            self._run(self.api.remote, "disable")
        else:
            self.use_remote(remote)

    def disable_remotes(self) -> None:
        self._run(self.api.remote, "disable")

    def check_updates(self, refresh: bool = False) -> None:
        """Ask the API about runtime updates in the background.

        ``refresh`` is the menu's "Check now": it skips the server's one-hour
        cache and reports the outcome.
        """
        self._last_update_check = time.monotonic()

        def work() -> None:
            try:
                self.updates = self.api.updates(refresh=refresh)
                self.updates_error = None
                if refresh:
                    count = len(available_updates(self.updates))
                    self.notify(f"{count} runtime update(s) available." if count else "All runtimes are up to date.")
            except ApiError as exc:
                self.updates_error = str(exc)
                if refresh:
                    self.notify(f"Update check failed: {exc}")
            self.on_change()

        self.background(work)

    def updates_due(self, now: float | None = None) -> bool:
        if self.state.error or self.state.unauthorized:
            return False
        now = time.monotonic() if now is None else now
        # Compared against the deadline: now - last can round to just under the
        # interval for large monotonic readings, deferring a due check.
        return not self._last_update_check or now >= self._last_update_check + UPDATE_CHECK_SECONDS

    def active_command(self) -> str | None:
        return (self.state.active or {}).get("command_line") if self.state.alive else None


def copy_to_clipboard(text: str) -> bool:
    try:
        if is_windows():
            result = run_hidden(["clip"], input=text, text=True, timeout=5, check=False)
        elif sys.platform == "darwin":
            result = run_hidden(["pbcopy"], input=text, text=True, timeout=5, check=False)
        else:
            return False
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def spawn_service(script: str, module: str, args: list[str], log_name: str) -> subprocess.Popen:
    """Run one of InferenceDeck's own services in the background, logging to the cache folder."""
    command = [sys.executable, "-m", module]
    if is_windows():
        # pythonw has no console, so nothing flashes even for a moment.
        pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        if os.path.isfile(pythonw):
            command[0] = pythonw
    elif importlib.util.find_spec("gguf") is None and shutil.which(script):
        # The Linux tray runs on the system Python (for GTK), which usually lacks
        # InferenceDeck's dependencies; the installed command has them.
        command = [str(shutil.which(script))]
    log_path = cache_dir() / "logs" / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        return subprocess.Popen(
            [*command, *args],
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            creationflags=NO_WINDOW.get("creationflags", 0),  # CREATE_NO_WINDOW on Windows
        )


def wait_healthy(url: str, seconds: float = 20) -> bool:
    api = ApiClient(url, token="")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if api.healthy():
            return True
        time.sleep(0.5)
    return False


def start_web_process(base_url: str = BASE_URL) -> bool:
    """Start inferencedeck-web in the background when it isn't running locally.

    Only for a loopback URL: a remote InferenceDeck is someone else's to start.
    Returns True once it answers, False if not started or not up within 20 s.
    """

    parsed = urlparse(base_url)
    if not is_local_url(base_url):
        return False
    spawn_service("inferencedeck-web", "inferencedeck.webui",
                  ["--host", parsed.hostname or "127.0.0.1", "--port", str(parsed.port or 8716)], "web.log")
    return wait_healthy(base_url)


def ensure_web(api: ApiClient) -> None:
    if not api.healthy() and os.environ.get("INFERENCEDECK_TRAY_START_WEB", "1") != "0":
        start_web_process()


def open_path(path: str | os.PathLike) -> None:
    """Open a file (or, off Windows, a URL) in whatever the desktop uses for it."""
    if is_windows():
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(
            ["open" if sys.platform == "darwin" else "xdg-open", str(path)],
            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            # Never Windows, so there is no console window to hide with CREATE_NO_WINDOW.
        )


def config_file() -> str:
    """config.json's path, created with the current defaults if there is none yet."""
    path = _config_path(None)
    if not path.is_file():
        AppConfig().save()
    return str(path)


ICON_COLOURS = {"running": "#37b66b", "paused": "#d9a441", "idle": "#6b7a8f", "error": "#d95b65"}


def make_icon_image(kind: str):
    from PIL import Image, ImageDraw

    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, size - 3, size - 3), radius=14, fill=ICON_COLOURS.get(kind, ICON_COLOURS["idle"]))
    # Three "deck" bars.
    for i, width in enumerate((40, 32, 24)):
        top = 16 + i * 12
        draw.rounded_rectangle((12, top, 12 + width, top + 7), radius=3, fill="white")
    return image


def menu_text(text: str) -> str:
    # Windows menus treat "&" as a keyboard-accelerator marker; "&&" shows one "&".
    return text.replace("&", "&&") if is_windows() else text


def remote_label(remote: dict[str, Any]) -> str:
    name = str(remote.get("display_name") or remote.get("name") or "")
    summary = remote.get("summary")
    return f"{name} ({summary})" if summary else name


def build_menu(pystray: Any, controller: TrayController, open_web: Callable[..., None], quit_tray: Callable[[], None]):
    """The shared menu (tray_menu.py) as a pystray menu that is rebuilt from the latest state."""
    from .tray_menu import Shell, menu_entries, pystray_items

    def show_command(command: str) -> None:
        copied = copy_to_clipboard(command)
        controller.notify("Active command copied to the clipboard." if copied else command)

    shell = Shell(open_web=open_web, open_url=lambda url: webbrowser.open(url), open_path=open_path, show_command=show_command, quit=quit_tray)
    return pystray.Menu(lambda: pystray_items(pystray, menu_entries(controller, shell), menu_text))


def run_poll(controller: TrayController, stop: threading.Event) -> None:
    """Keep the controller's state current until ``stop`` is set."""
    auth_delay = 0.0
    while not stop.is_set():
        try:
            controller.refresh()
            if controller.updates_due():
                controller.check_updates()
        except Exception as exc:  # one bad update must not freeze the tray for good
            sys.stderr.write(f"inferencedeck tray refresh failed: {exc}\n")
        wait, auth_delay = next_poll_delay(controller.state, auth_delay)
        stop.wait(wait)


def main() -> int:
    if sys.platform.startswith("linux"):
        from . import tray_gtk

        return tray_gtk.main()
    try:
        import pystray
    except ImportError:
        sys.stderr.write("The tray needs extra packages: pip install inferencedeck[tray]\n")
        return 1

    api = ApiClient()
    ensure_web(api)

    icon = pystray.Icon("inferencedeck", make_icon_image("idle"), "InferenceDeck")
    stop = threading.Event()

    def notify(message: str) -> None:
        try:
            icon.notify(message, "InferenceDeck")
        except Exception:  # notifications are best effort
            pass

    drawn: list[Any] = [None]

    def on_change() -> None:
        from .tray_menu import signature

        state = controller.state
        # Redraw only what changed: rebuilding the menu disturbs one that is open.
        look = (state.kind, state.status_text(), signature(controller))
        if look == drawn[0]:
            return
        drawn[0] = look
        icon.icon = make_icon_image(state.kind)
        # Plain ASCII: some tray backends (X11) can't encode other characters in a tooltip.
        icon.title = f"InferenceDeck - {state.status_text()}".replace("\u2014", "-")[:127]
        icon.update_menu()

    controller = TrayController(api, notify, on_change)

    def quit_tray() -> None:
        stop.set()
        icon.stop()

    icon.menu = build_menu(pystray, controller, lambda page="": webbrowser.open(api.base_url + page), quit_tray)

    def poll(_icon: Any) -> None:
        _icon.visible = True
        run_poll(controller, stop)

    icon.run(setup=poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
