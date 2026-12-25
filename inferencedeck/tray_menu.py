"""The tray menu, defined once for every tray.

``menu_entries`` turns the controller's current state into a plain tree of
``Entry`` objects; tray.py draws it with pystray (Windows, macOS) and
tray_gtk.py with GTK (Linux). Add a feature here and every tray has it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from .tray import (
    CONTEXT_PRESETS,
    GATEWAY_URL,
    TrayController,
    available_updates,
    chat_url,
    config_file,
    is_parked,
    last_server,
    release_url,
    remote_label,
    server_name,
    update_entry_label,
    updates_label,
)

GIB = 1024**3
# Same choices as the web UI's Auto-release buttons.
IDLE_PRESETS = ((0, "Off"), (900, "After 15 minutes"), (1800, "After 30 minutes"), (3600, "After 1 hour"))


@dataclass
class Entry:
    label: str = ""
    action: Callable[[], None] | None = None
    enabled: bool = True
    # None: a plain item; True/False: an item with a check mark.
    checked: bool | None = None
    children: list["Entry"] | None = None
    default: bool = False
    separator: bool = False


SEPARATOR = Entry(separator=True)


def info(label: str) -> Entry:
    return Entry(label, enabled=False)


@dataclass
class Shell:
    """What a menu item needs from the desktop it runs on."""

    # Called with nothing, or a page fragment such as "/#download".
    open_web: Callable[..., None]
    open_url: Callable[[str], Any]
    open_path: Callable[[str], None]
    show_command: Callable[[str], None]
    quit: Callable[[], None]


def _gb(value: Any) -> str:
    return f"{(value or 0) / GIB:.1f}"


def _model_label(profile: dict[str, Any], gpu_bytes: int) -> str:
    model = profile.get("model") or {}
    name = str(profile.get("name") or profile.get("mode"))
    # A profile made from a model file is named after it; don't say it twice.
    label = name if profile.get("auto") else f"{name} — {model.get('name') or 'unresolved'}"
    size = int(model.get("size_bytes") or 0)
    if size:
        label += f" ({_gb(size)} GB)"
        if gpu_bytes and size > gpu_bytes:
            label += " · too big for this GPU"
    return label


def _pick(controller: TrayController, action: Callable[[str], None], *, needs_local: bool = True,
          loaded: set[str] | None = None) -> list[Entry]:
    """One item per profile that runs ``action(mode)``; ``loaded`` adds check marks."""
    state = controller.state
    gpu_bytes = sum(int(g.get("vram_total_bytes") or 0) for g in controller.gpus)
    items = [
        Entry(_model_label(p, gpu_bytes), lambda mode=str(p.get("mode")): action(mode),
              enabled=bool(p.get("launchable")) and not (needs_local and state.remote_active),
              checked=None if loaded is None else p.get("mode") in loaded)
        for p in state.profiles
    ]
    return items or [info("No models found")]


def _start_items(controller: TrayController) -> list[Entry]:
    items = _pick(controller, controller.start)
    presets = (controller.details.get("sampling") or {}).get("presets") or []
    if presets and controller.state.profiles:
        items += [SEPARATOR, Entry("With sampling preset", children=[
            Entry(str(p.get("label") or p.get("key")), children=_pick(
                controller, lambda mode, key=str(p.get("key")): controller.start(mode, {"sampling_preset": key})))
            for p in presets
        ])]
    return items


def _remote_items(controller: TrayController) -> list[Entry]:
    items = []
    offline = controller.tailscale_problem()
    for remote in controller.state.remotes:
        if remote.get("enabled"):
            suffix = " — active"
        elif not remote.get("selectable"):
            suffix = f" — set ${remote.get('api_key_env')}" if remote.get("api_key_env") else f" — {remote.get('error') or 'invalid'}"
        else:
            suffix = " — Tailscale is off" if offline and remote.get("transport") == "tailscale" else ""
        items.append(Entry(f"{remote_label(remote)}{suffix}", lambda r=remote: controller.toggle_remote(r),
                           enabled=bool(remote.get("enabled") or remote.get("selectable")), checked=bool(remote.get("enabled"))))
    return [*items, SEPARATOR, Entry("Disable all remote/cloud models", controller.disable_remotes)]


def _server_items(controller: TrayController, shell: Shell, server: dict[str, Any] | None) -> list[Entry]:
    """Everything one server can do. ``None`` gives the same items, disabled, so the menu keeps its shape."""
    s = server or {}
    alive, parked = bool(s.get("running")), is_parked(s)
    paused = alive and bool(s.get("suspended"))
    live = alive and not paused
    ctx = int(s.get("ctx_size") or 0)
    own_idle = s.get("idle_release_seconds")
    default_idle = controller.state.idle_default
    log = str(s.get("stderr_log") or "")

    def act(action: str) -> Callable[[], None]:
        return lambda: controller.act(action, server=server)

    idle = [Entry(label, lambda n=seconds: controller.set_idle(s, n),
                  checked=(default_idle if own_idle is None else own_idle) == seconds) for seconds, label in IDLE_PRESETS]
    if own_idle is not None:
        idle.append(Entry("Use the app default", lambda: controller.set_idle(s, None)))
    return [
        Entry("Pause (model stays in VRAM)", act("suspend"), enabled=live),
        Entry("Resume", act("resume"), enabled=paused),
        Entry("Release GPU", act("release"), enabled=alive),
        Entry("Restore", act("restore"), enabled=parked),
        Entry("Reload & restart", act("restart"), enabled=live),
        Entry("Context size", enabled=live or parked, children=[
            Entry(f"{size // 1024}K", lambda n=size: controller.set_context(n, server), checked=ctx == size)
            for size in CONTEXT_PRESETS]),
        Entry("Auto-release GPU when idle", enabled=live or parked, children=idle),
        Entry("Forget released server" if parked else "Stop server", act("stop"), enabled=alive or parked),
        Entry("Live logs", lambda: shell.open_web(f"/#logs={quote(str(s.get('id')), safe='')}"), enabled=alive or parked),
        Entry("Open log file", lambda: shell.open_path(log), enabled=controller.local and bool(log) and os.path.isfile(log)),
        Entry("Copy active command", lambda: shell.show_command(str(s.get("command_line"))),
              enabled=alive and bool(s.get("command_line"))),
    ]


def _performance_items(controller: TrayController) -> list[Entry]:
    recent = (controller.details.get("benchmarks") or {}).get("benchmarks") or []
    return [
        Entry("Benchmark", children=_pick(controller, controller.benchmark)),
        Entry("Check GPU fit", children=_pick(controller, controller.fit, needs_local=False)),
        SEPARATOR,
        *([info(f"{b.get('mode')}: {b.get('tokens_per_second', '—')} tokens/s") for b in reversed(recent[-5:])]
          or [info("No benchmarks yet")]),
    ]


def _runtime_items(controller: TrayController) -> list[Entry]:
    runtime = controller.details.get("runtime") or {}
    automatic = runtime.get("requested", "auto") == "auto"
    items = [Entry("Automatic", lambda: controller.set_runtime("auto"), checked=automatic)]
    for build in runtime.get("candidates") or []:
        ok = bool(build.get("compatible"))
        items.append(Entry(f"{build.get('label')}{'' if ok else ' — ' + str(build.get('incompatible_reason'))}",
                           lambda r=str(build.get("id")): controller.set_runtime(r), enabled=ok,
                           checked=not automatic and bool(build.get("selected"))))
    selected = runtime.get("selected") or {}
    return [*items, SEPARATOR, info(f"In use: {selected.get('label')}" if selected else "No llama.cpp build found")]


def _machine_items(controller: TrayController) -> list[Entry]:
    items = []
    for host in (controller.details.get("fleet") or {}).get("hosts") or []:
        if not host.get("reachable"):
            items.append(info(f"{host.get('name')}: offline"))
            continue
        loaded = [str(s.get("model") or s.get("profile")) for s in host.get("servers") or [] if s.get("running")]
        free = host.get("free_vram_bytes")
        items.append(info(f"{host.get('name')}{' (this machine)' if host.get('local') else ''}: "
                          f"{', '.join(loaded) or 'nothing loaded'}{f' · {_gb(free)} GB free' if free is not None else ''}"))
    return [*items, SEPARATOR, Entry("Which machine should run…", children=_pick(controller, controller.best_machine, needs_local=False))]


def _gateway_items(controller: TrayController, shell: Shell) -> list[Entry]:
    ours = controller.gateway_process is not None and controller.gateway_process.poll() is None
    return [
        info(f"{'Running' if controller.gateway_running else 'Not running'} · {GATEWAY_URL}/v1"),
        Entry("Start gateway", controller.start_gateway, enabled=not controller.gateway_running and not ours),
        Entry("Stop gateway", controller.stop_gateway, enabled=ours),
    ]


def _system_items(controller: TrayController) -> list[Entry]:
    hardware = controller.details.get("hardware") or {}
    tailscale = controller.details.get("tailscale") or {}
    memory = (hardware.get("memory") or {}).get("total_bytes")
    items = [info(f"GPU: {g.get('name')}") for g in controller.gpus] or [info("GPU: none detected")]
    items.append(info(f"CPU: {(hardware.get('cpu') or {}).get('name') or 'unknown'}"))
    if memory:
        items.append(info(f"Memory: {_gb(memory)} GB"))
    items.append(info(f"Models found: {sum(1 for p in controller.state.profiles if p.get('model'))}"))
    if tailscale:
        address = f" ({tailscale['address']})" if tailscale.get("address") else ""
        items.append(info(f"{tailscale.get('message')}{address}"))
    return items


def _config_problems(controller: TrayController) -> list[str]:
    problems = [f"{f.get('label')}: edit not applied, still using the {f.get('using')}" for f in controller.state.config_rejected]
    problems += [f"{os.path.basename(str(e.get('file')))}: {e.get('message')}"
                 for e in (controller.details.get("config") or {}).get("errors") or []]
    return problems[:10]


def _update_items(controller: TrayController, shell: Shell) -> list[Entry]:
    items = []
    for update in available_updates(controller.updates):
        url = release_url(update)
        items.append(Entry(update_entry_label(update), (lambda u=url: shell.open_url(u)) if url else None, enabled=bool(url)))
    return [*items, SEPARATOR, Entry("Check now", lambda: controller.check_updates(refresh=True))]


def menu_entries(controller: TrayController, shell: Shell) -> list[Entry]:
    """The whole menu for the controller's current state."""
    state = controller.state
    active, others = state.active, state.others
    online = not state.error
    chat = chat_url(active, controller.base_url)
    last = last_server(state)
    loaded = {str(s.get("mode")) for s in state.servers if s.get("running")}

    top = [info(state.status_text())]
    top += [info(f"GPU memory: {_gb(g.get('vram_used_bytes'))} of {_gb(g['vram_total_bytes'])} GB used")
            for g in controller.gpus if g.get("vram_total_bytes")]
    if controller.tailscale_problem():
        top.append(info(f"⚠ {controller.tailscale_problem()}: other machines can't be reached"))
    problems = _config_problems(controller)
    if problems:
        top.append(Entry("⚠ Configuration problems", children=[info(p) for p in problems]))
    if controller.offer:
        top.append(Entry(f"⚠ {controller.offer.title}", children=[
            *([info(controller.offer.message)] if controller.offer.message else []),
            *[Entry(label, action) for label, action in controller.offer.choices],
            SEPARATOR, Entry("Cancel", controller.dismiss_offer)]))

    menu = [
        *top, SEPARATOR,
        Entry("Open Web UI", lambda: shell.open_web(), default=True),
        Entry("Open chat UI", lambda: shell.open_url(chat), enabled=bool(chat)),
        SEPARATOR,
        Entry(f"Start {last.get('mode')}" if last else "Start last model", controller.start_last,
              enabled=online and bool(last) and active is None and not state.remote_active),
        Entry("Model", enabled=online, children=_pick(controller, controller.switch, loaded=loaded)),
        Entry("Start alongside", enabled=online, children=_start_items(controller)),
        Entry("Remote & cloud models", enabled=online, children=_remote_items(controller)),
        SEPARATOR,
        *_server_items(controller, shell, active),
    ]
    if others:
        menu.append(Entry("Other servers", children=[
            Entry(f"{server_name(s)} — {'released' if is_parked(s) else 'paused' if s.get('suspended') else 'running'}",
                  children=_server_items(controller, shell, s)) for s in others]))
    menu += [
        SEPARATOR,
        Entry("Performance", enabled=online, children=_performance_items(controller)),
        Entry("llama.cpp runtime", enabled=online, children=_runtime_items(controller)),
    ]
    if (controller.details.get("fleet") or {}).get("peers"):
        menu.append(Entry("Machines", enabled=online, children=_machine_items(controller)))
    if controller.local:
        menu.append(Entry("Gateway (OpenAI & Anthropic API)", enabled=online, children=_gateway_items(controller, shell)))
    menu += [
        Entry("Download models…", lambda: shell.open_web("/#download"), enabled=online),
        Entry(updates_label(controller.updates, controller.updates_error), children=_update_items(controller, shell)),
        Entry("System", enabled=online, children=_system_items(controller)),
    ]
    if controller.local:
        menu.append(Entry("Open config file", lambda: shell.open_path(config_file())))
    return [*menu, SEPARATOR, Entry("Exit tray", shell.quit)]


def _look(entries: Iterable[Entry]) -> tuple:
    return tuple((e.label, e.enabled, e.checked, e.separator, _look(e.children) if e.children is not None else None) for e in entries)


def signature(controller: TrayController) -> tuple:
    """Changes whenever a drawn menu is out of date, in how it looks or in which server its items act on."""
    nothing = lambda *_: None  # noqa: E731
    shell = Shell(nothing, nothing, nothing, nothing, nothing)
    state = controller.state
    targets = tuple((s.get("id"), s.get("command_line"), s.get("stderr_log")) for s in state.servers)
    return _look(menu_entries(controller, shell)), targets, id(controller.offer), tuple(r.get("name") for r in state.remotes)


def pystray_items(pystray: Any, entries: Iterable[Entry], text: Callable[[str], str]) -> list[Any]:
    items = []
    for e in entries:
        if e.separator:
            items.append(pystray.Menu.SEPARATOR)
            continue
        # pystray picks how to call an action from its argument count, so give it one that takes none.
        run = (lambda action: lambda: action())(e.action) if e.action else None
        items.append(pystray.MenuItem(
            text(e.label),
            pystray.Menu(*pystray_items(pystray, e.children, text)) if e.children is not None else run,
            enabled=e.enabled, default=e.default,
            checked=None if e.checked is None else (lambda value: lambda _item: value)(e.checked),
        ))
    return items
