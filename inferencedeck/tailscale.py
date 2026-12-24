"""Is this machine connected to its tailnet?

Tailscale is how InferenceDeck reaches models on other machines, so the tray and
web UI say plainly when it is missing or signed out instead of leaving a remote
model looking broken. Read-only: this never starts, stops or configures Tailscale.
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .paths import is_windows
from .proc import run as run_hidden

CACHE_SECONDS = 15.0
_TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))

_lock = threading.Lock()
_cached: tuple[float, dict[str, Any]] | None = None


def find_cli() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    # The Windows and macOS apps don't always put the CLI on PATH.
    if is_windows():
        places = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"]
    elif sys.platform == "darwin":
        places = [Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale")]
    else:
        places = []
    return next((str(p) for p in places if p.is_file()), None)


def is_tailnet_url(url: str) -> bool:
    """True for a MagicDNS name or tailnet address (bare host names can't be told apart from LAN ones)."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    if host.endswith(".ts.net"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(address in network for network in _TAILNET)


def _result(state: str, message: str, address: str | None = None) -> dict[str, Any]:
    return {"connected": state == "connected", "state": state, "message": message, "address": address}


def read_status() -> dict[str, Any]:
    cli = find_cli()
    if not cli:
        return _result("not_installed", "Tailscale is not installed")
    try:
        out = run_hidden([cli, "status", "--json", "--peers=false"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=5, check=False)
        data = json.loads(out.stdout)
        backend = data.get("BackendState")
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return _result("not_running", "Tailscale is not running")
    if backend == "Running":
        addresses = data.get("TailscaleIPs") or []
        return _result("connected", "Tailscale connected", str(addresses[0]) if addresses else None)
    if backend in ("NeedsLogin", "NeedsMachineAuth"):
        return _result("signed_out", "Tailscale needs you to sign in")
    return _result("not_running", "Tailscale is not connected")


def status() -> dict[str, Any]:
    """The current state, cached briefly because every open tray and browser asks."""
    global _cached
    with _lock:
        now = time.monotonic()
        if _cached is None or now - _cached[0] > CACHE_SECONDS:
            _cached = (now, read_status())
        return dict(_cached[1])
