from __future__ import annotations

import argparse
import ssl
import sys
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

from .auth import AuthState, validate_bind_security
from .config import AppConfig
from .control import ControlPlane
from .config_check import check_all, format_report
from .control_api import ControlRequestHandler
from .otlp import start_exporter
from .telemetry_history import start_sampler
from .idle import start_idle_monitor


ASSET_TYPES = {
    "/app.js": "text/javascript; charset=utf-8",
    "/styles.css": "text/css; charset=utf-8",
    "/telemetry.js": "text/javascript; charset=utf-8",
    "/fleet.js": "text/javascript; charset=utf-8",
    "/download.js": "text/javascript; charset=utf-8",
}

TLS_HANDSHAKE_TIMEOUT_SECONDS = 10.0


class WebRequestHandler(ControlRequestHandler):
    def _asset(self, path: str, content_type: str) -> None:
        asset = files("inferencedeck.web").joinpath(path)
        body = asset.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        clean = self.path.split("?", 1)[0]
        if clean == "/":
            self._asset("index.html", "text/html; charset=utf-8")
            return
        if clean in ASSET_TYPES:
            self._asset(clean.lstrip("/"), ASSET_TYPES[clean])
            return
        super().do_GET()


class _TLSServer(ThreadingHTTPServer):
    """Does each TLS handshake on the connection's own thread, with a time limit.

    Handshaking inside accept() would let one client that connects and says
    nothing hold up everyone else.
    """

    def finish_request(self, request, client_address) -> None:
        request.settimeout(TLS_HANDSHAKE_TIMEOUT_SECONDS)
        try:
            request.do_handshake()
        except OSError:
            return  # not a TLS client, or a silent one
        super().finish_request(request, client_address)


def make_server(
    host: str = "127.0.0.1",
    port: int = 8716,
    control_plane: ControlPlane | None = None,
    auth_state: AuthState | None = None,
    certfile: str | None = None,
    keyfile: str | None = None,
    *,
    allow_insecure_http: bool = False,
) -> ThreadingHTTPServer:
    """Build the server; with ``certfile`` it speaks HTTPS and marks the session cookie Secure."""
    auth = auth_state or AuthState()
    validate_bind_security(host, auth, tls=bool(certfile), allow_insecure_http=allow_insecure_http)
    handler = type("BoundWebRequestHandler", (WebRequestHandler,), {})
    handler.control_plane = control_plane or ControlPlane()
    handler.auth_state = auth
    handler.secure_cookies = bool(certfile)
    server = (_TLSServer if certfile else ThreadingHTTPServer)((host, port), handler)
    if certfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(certfile, keyfile or None)
        server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    return server


def serve(
    host: str = "127.0.0.1",
    port: int = 8716,
    control_plane: ControlPlane | None = None,
    auth_state: AuthState | None = None,
    certfile: str | None = None,
    keyfile: str | None = None,
    *,
    allow_insecure_http: bool = False,
) -> None:
    server = make_server(
        host, port, control_plane, auth_state, certfile, keyfile, allow_insecure_http=allow_insecure_http
    )
    config = AppConfig.load()
    start_sampler(config.telemetry_sample_seconds, config.telemetry_retention_days)
    try:
        start_exporter(config.otlp_endpoint, config.otlp_export_seconds)
    except ValueError as exc:
        # A bad export setting shouldn't keep the control panel from starting.
        print(f"inferencedeck-web: OpenTelemetry export disabled: {exc}", file=sys.stderr)
    # This process owns server state, so it is the one that releases idle servers.
    start_idle_monitor()
    server.serve_forever()


def main() -> int:
    parser = argparse.ArgumentParser(description="InferenceDeck local web control panel")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8716)
    parser.add_argument("--certfile", help="PEM certificate (with chain) to serve HTTPS; needed off loopback unless on Tailscale")
    parser.add_argument("--keyfile", help="PEM private key, if not included in --certfile")
    parser.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="allow a plain-HTTP non-loopback bind (credentials travel unencrypted)",
    )
    parser.add_argument(
        "--check-config", action="store_true",
        help="Validate config.json, models.json and remote endpoints, print the result and exit.",
    )
    args = parser.parse_args()
    if args.keyfile and not args.certfile:
        parser.error("--keyfile needs --certfile")
    report = check_all()
    if args.check_config:
        print(format_report(report))
        return 1 if report["errors"] else 0
    if report["errors"] or report["warnings"]:
        # A broken config.json silently falls back to defaults, so say so up front.
        print(format_report(report), file=sys.stderr)
    serve(args.host, args.port, certfile=args.certfile, keyfile=args.keyfile, allow_insecure_http=args.allow_insecure_http)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
