"""Local HTTP API over the robot tools (agent/tools.py). Standard library only.

  GET  /              this help
  GET  /status        mode (real or simulated), detector, what the jaws hold, the last frame
  GET  /tools         the tool list: names, descriptions, JSON input schemas
  POST /tools/<name>  run one tool; body = its JSON arguments ({} when it takes none)
  POST /rerun         open the Rerun 3D viewer on this computer: point cloud, objects, live arm twin
  POST /reset         forget all objects and observations, clear the 3D view (the arm does not move)
  GET  /objects       the object memory (same as find_objects with query "")
  GET  /frame.jpg     the last annotated camera frame (both cameras, labels)
  GET  /depth.jpg     the last depth map in colour (near red, far blue, no depth black)
  GET  /anaglyph.jpg  the last rectified pair overlaid: left in blue, right in red

Only 127.0.0.1. Browsers may call it only from a page served by this machine (localhost / 127.0.0.1 /
[::1], any port: the station viewer's Robot Pick page); any other web page gets 403, so a site open in
the browser cannot drive the arm. curl and scripts send no Origin and are allowed. One tool runs at a time (there is one arm). Real moves still ask for 'go' in the terminal
running the server: the request waits until the operator answers.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from robot_pick.agent.tools import TOOL_SPECS

HELP = __doc__
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
DATA = Path(__file__).resolve().parents[2] / "data"
IMAGES = {  # path -> (RobotTools attribute with the latest file, file from an earlier run)
    "/frame.jpg": ("last_frame", "observe_last.jpg"),
    "/depth.jpg": ("last_depth", "depth_last.jpg"),
    "/anaglyph.jpg": ("last_anaglyph", "anaglyph_last.jpg"),
}


def origin_allowed(origin: str | None) -> bool:
    """No Origin (curl, scripts) or a page served by this machine."""
    if origin is None:
        return True
    from urllib.parse import urlsplit

    try:
        u = urlsplit(origin)
    except ValueError:
        return False
    host = f"[{u.hostname}]" if u.hostname and ":" in u.hostname else u.hostname
    return u.scheme in ("http", "https") and host in LOCAL_HOSTS


def make_server(tools, port: int) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _cors_ok(self) -> bool:
            origin = self.headers.get("origin")
            if origin_allowed(origin):
                return True
            self._send(403, json.dumps({"ok": False, "error": f"origin {origin} not allowed"}).encode())
            return False

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            origin = self.headers.get("origin")
            if origin and origin_allowed(origin):
                self.send_header("access-control-allow-origin", origin)
                self.send_header("vary", "origin")
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(body)))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, indent=1, default=str).encode())

        def do_OPTIONS(self):  # CORS preflight for the viewer's JSON POSTs
            if not self._cors_ok():
                return
            self.send_response(204)
            self.send_header("access-control-allow-origin", self.headers.get("origin") or "*")
            self.send_header("access-control-allow-methods", "GET, POST, OPTIONS")
            self.send_header("access-control-allow-headers", "content-type")
            self.send_header("access-control-max-age", "600")
            self.send_header("vary", "origin")
            self.end_headers()

        def do_GET(self):
            if not self._cors_ok():
                return
            path = self.path.split("?", 1)[0]
            if path == "/status":
                self._json(200, {"ok": True, "real": tools.real,
                                 "backend": tools.backend or tools.cfg["detect"]["backend"],
                                 "holding": tools.held["label"] if tools.held else None,
                                 "busy": lock.locked(), "frame": tools.last_frame,
                                 "awaiting_go": tools.awaiting_go})
            elif path == "/":
                self._send(200, HELP.encode(), "text/plain; charset=utf-8")
            elif path == "/tools":
                self._json(200, TOOL_SPECS)
            elif path == "/objects":
                with lock:
                    self._json(200, tools.call("find_objects", {"query": ""}))
            elif path in IMAGES:
                attr, fallback = IMAGES[path]
                f = getattr(tools, attr, None) or str(DATA / fallback)
                if Path(f).exists():
                    self._send(200, Path(f).read_bytes(), "image/jpeg")
                else:
                    self._json(404, {"ok": False, "error": "no picture yet: POST /tools/refresh_view"})
            else:
                self._json(404, {"ok": False, "error": f"no {path}; see GET /"})

        def do_POST(self):
            if not self._cors_ok():
                return
            path = self.path.split("?", 1)[0]
            if path in ("/rerun", "/reset"):
                print(f"\n[api] {path}")
                with lock:
                    try:
                        result = tools.launch_rerun() if path == "/rerun" else tools.reset_memory()
                    except Exception as e:
                        result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                print(f"[api] {path} -> {result}")
                self._json(200, result)
                return
            if not path.startswith("/tools/"):
                self._json(404, {"ok": False, "error": f"no {path}; see GET /"})
                return
            name = path[len("/tools/"):]
            n = int(self.headers.get("content-length") or 0)
            try:
                args = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(args, dict):
                    raise ValueError("the body must be a JSON object")
            except ValueError as e:
                self._json(400, {"ok": False, "error": f"bad JSON body: {e}"})
                return
            print(f"\n[api] {name} {json.dumps(args)}")
            with lock:
                result = tools.call(name, args)
            print(f"[api] {name} -> {json.dumps(result, default=str)[:300]}")
            # 404 for an unknown tool; otherwise 200 with ok true/false (a failed pick is an answer, not an error)
            self._json(404 if name not in {t["name"] for t in TOOL_SPECS} else 200, result)

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def cmd_serve(cfg: dict, args) -> int:
    from robot_pick.agent.tools import RobotTools

    tools = RobotTools(cfg, real=args.real, backend=args.backend)
    httpd = make_server(tools, args.port)
    mode = "REAL arm: every move asks for 'go' here" if args.real else "SIMULATED motion (twin); cameras are real"
    print(f"robot tools API on http://127.0.0.1:{args.port}  ({mode})\n"
          f"  curl http://127.0.0.1:{args.port}/tools\n"
          f"  curl -X POST http://127.0.0.1:{args.port}/tools/find_objects -d '{{\"query\": \"red ball\"}}'\n"
          "Ctrl+C stops.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        tools.close()
    return 0
