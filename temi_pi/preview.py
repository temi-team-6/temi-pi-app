from __future__ import annotations

import hmac
import logging
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlsplit

log = logging.getLogger("preview")

BOUNDARY = "frame"
PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Pi 카메라</title>
<body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
<img src="/stream?token={token}" style="width:100%;max-width:960px;display:block;margin:auto">
<p style="text-align:center">초록 시작선 · 빨강 끝선 · 노랑 발목 · 하늘색 다른 관절(측정 중일 때)</p>
</body>"""


class PreviewServer:
    """Serves the newest camera frame with the course drawn on it: / page, /stream MJPEG, /frame.jpg snapshot
    (/frame.jpg?raw=1 without drawing, for tuning the tape colour).

    The camera sees participants, so every request needs ?token=<PI_TOKEN>.
    """

    def __init__(self, port: int, token: str, render: Callable[[bool], bytes | None], *,
                 busy: Callable[[], bool] = lambda: False, fps: float = 5.0, busy_fps: float = 2.0) -> None:
        self._token = token
        self._render = render
        self._busy = busy
        self._fps = fps
        self._busy_fps = busy_fps
        self._closed = threading.Event()
        self._server = ThreadingHTTPServer(("0.0.0.0", port), self._handler())
        self._server.daemon_threads = True

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    def start(self) -> None:
        threading.Thread(target=self._server.serve_forever, name="preview", daemon=True).start()
        log.info("camera preview on port %s (add ?token=<PI_TOKEN>)", self.port)

    def close(self) -> None:
        self._closed.set()
        self._server.shutdown()
        self._server.server_close()

    def _interval(self) -> float:
        return 1.0 / (self._busy_fps if self._busy() else self._fps)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                url = urlsplit(self.path)
                query = parse_qs(url.query)
                token = query.get("token", [""])[0]
                if not hmac.compare_digest(token.encode(), preview._token.encode()):
                    self.send_error(403, "token required")
                    return
                match url.path:
                    case "/":
                        self._send(200, "text/html; charset=utf-8", PAGE.format(token=quote(token)).encode())
                    case "/frame.jpg":
                        jpeg = preview._render(query.get("raw", [""])[0] == "1")
                        if jpeg is None:
                            self.send_error(503, "no camera frame yet")
                        else:
                            self._send(200, "image/jpeg", jpeg)
                    case "/stream":
                        self._stream()
                    case _:
                        self.send_error(404)

            def _send(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while not preview._closed.is_set():
                        jpeg = preview._render(False)
                        if jpeg is not None:
                            self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                             f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                            self.wfile.flush()
                        preview._closed.wait(preview._interval())
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Handler
