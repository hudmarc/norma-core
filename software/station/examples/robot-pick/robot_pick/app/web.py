"""A tiny local web page that shows the latest image (headless OpenCV has no windows)."""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


class LatestImageServer:
    def __init__(self, port: int, title: str = "robot_pick"):
        self._jpg = b""
        page = (f"<!doctype html><title>{title}</title><body style='margin:0;background:#111'>"
                "<img id=i style='max-width:100%'><script>setInterval(()=>{document.getElementById('i').src="
                "'/latest.jpg?'+Date.now()},250)</script>").encode()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                img = self.path.startswith("/latest.jpg")
                body = server._jpg if img else page
                self.send_response(200)
                self.send_header("content-type", "image/jpeg" if img else "text/html")
                self.send_header("content-length", str(len(body)))
                self.send_header("cache-control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def update(self, img_bgr: np.ndarray) -> None:
        self._jpg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
