"""Standalone browser interface for MRCC input and output on loopback."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit
import webbrowser

from .esalc_editor import prepare_esalc_input
from .mrcc_output import analyze_mrcc_output
from .mrcc_geometry import prepare_mrcc_geometry

_ASSETS = {
    "/": ("esalc-editor.html", "text/html"),
    "/esalc-editor.html": ("esalc-editor.html", "text/html"),
    "/keymaker-modern.css": ("keymaker-modern.css", "text/css"),
    "/esalc-editor.css": ("esalc-editor.css", "text/css"),
    "/esalc-editor.js": ("esalc-editor.js", "text/javascript"),
}


def create_server(port: int = 3013, *, lcb26_root: Path | None = None) -> ThreadingHTTPServer:
    token = secrets.token_urlsafe(32)
    web = Path(__file__).with_name("web")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = urlsplit(self.path).path
            if route == "/api/bootstrap":
                self._json({"session_token": token, "mrcc_only": True})
            elif route in _ASSETS:
                name, content_type = _ASSETS[route]
                self._send((web / name).read_bytes(), content_type)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.headers.get("X-Matrix-Session") != token:
                self._json({"error": "Invalid local session."}, HTTPStatus.FORBIDDEN)
                return
            try:
                limit = 32_000_000 if self.path == "/api/mrcc-output" else 2_000_000
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= limit:
                    raise ValueError("Invalid request size.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid request body.")
                if self.path == "/api/esalc-input":
                    response = prepare_esalc_input({**payload, "engine": "mrcc"})
                elif self.path == "/api/mrcc-geometry":
                    response = prepare_mrcc_geometry(payload, lcb26_root)
                elif self.path == "/api/mrcc-output":
                    response = analyze_mrcc_output(str(payload.get("output", "")))
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
            except (OSError, ValueError, RuntimeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._json(response)

        def _json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(json.dumps(data, ensure_ascii=False).encode(), "application/json", status)

        def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the standalone MRCC interface")
    parser.add_argument("--port", type=int, default=3013)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--lcb26", type=Path, help="LCB26 directory for optional ZAFF0 preparation")
    args = parser.parse_args()
    lcb26 = args.lcb26
    if lcb26 is None and (matrix_home := os.environ.get("MATRIX_HOME")):
        lcb26 = Path(matrix_home) / "data" / "lcb26"
    with create_server(args.port, lcb26_root=lcb26) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"MRCC: {url}", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
