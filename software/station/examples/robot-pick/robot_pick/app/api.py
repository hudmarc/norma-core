"""Local HTTP API over the robot tools (agent/tools.py). Standard library only.

  GET  /              this help
  GET  /status        mode (real or simulated), detector, what the jaws hold, the last frame
  GET  /tools         the tool list: names, descriptions, JSON input schemas
  POST /tools/<name>  run one tool; body = its JSON arguments ({} when it takes none)
  POST /rerun         open the Rerun 3D viewer on this computer: point cloud, objects, live arm twin
  POST /reset         forget all objects and observations, clear the 3D view (the arm does not move)
  POST /autolook      {"enabled": true, "interval_s": 1.0 | null, "look_for": [...]}: look again and again
                      from where the arm is (never moves it); interval null = as fast as it can.
                      {"enabled": false} stops. Tool calls always go first.
  GET  /objects       the object memory (same as find_objects with query "")
  GET  /frame.jpg     the last annotated camera frame (both cameras, labels)
  GET  /depth.jpg     the last depth map in colour (near red, far blue, no depth black)
  GET  /anaglyph.jpg  the last rectified pair overlaid: left in blue, right in red

Only 127.0.0.1. Browsers may call it only from a page served by this machine (localhost / 127.0.0.1 /
[::1], any port: the station viewer's Robot Pick page); any other web page gets 403, so a site open in
the browser cannot drive the arm. curl and scripts send no Origin and are allowed. One tool runs at a
time (there is one arm). Real moves still ask for 'go' in the terminal
running the server: the request waits until the operator answers.
"""
from __future__ import annotations

import json
import threading
import time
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


class Gate:
    """One thing uses the cameras and arm at a time. Requests (tool calls, /reset, /rerun) take it with
    `request()`; auto-look takes it only when no request is running or waiting."""

    def __init__(self):
        self.lock = threading.Lock()
        self._m = threading.Lock()
        self.waiting = 0
        self.tool: str | None = None  # the request holding it, for /status "busy"

    def request(self, name: str):
        gate = self

        class _Ctx:
            def __enter__(self):
                with gate._m:
                    gate.waiting += 1
                gate.lock.acquire()
                with gate._m:
                    gate.waiting -= 1
                gate.tool = name

            def __exit__(self, *exc):
                gate.tool = None
                gate.lock.release()

        return _Ctx()

    def try_background(self) -> bool:
        with self._m:
            if self.waiting:
                return False
        return self.lock.acquire(timeout=0.2)


class AutoLook:
    """Looks again and again from where the arm is: observe only, the arm never moves. Paced by
    interval_s (None = back to back). Steps aside whenever a request is running or waiting."""

    def __init__(self, tools, gate: Gate):
        self.tools, self.gate = tools, gate
        self.enabled, self.interval_s, self.look_for = False, None, []
        self.count, self.last_ms, self.last_at, self.error = 0, None, None, None
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def set(self, enabled: bool, interval_s: float | None = None, look_for: list[str] | None = None) -> dict:
        if interval_s is not None and not (isinstance(interval_s, (int, float)) and 0 <= interval_s <= 3600):
            raise ValueError("interval_s: seconds between looks, 0-3600, or null for as fast as possible")
        self.enabled, self.interval_s = bool(enabled), (float(interval_s) if interval_s else None)
        self.look_for = [str(w) for w in (look_for or [])]
        self.error = None
        self._wake.set()  # a sleeping loop picks up the new settings now
        if self.enabled and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._run, daemon=True, name="autolook")
            self._thread.start()
        return self.state()

    def state(self) -> dict:
        return {"enabled": self.enabled, "interval_s": self.interval_s, "look_for": self.look_for,
                "count": self.count, "last_ms": self.last_ms, "last_at": self.last_at, "error": self.error}

    def _run(self) -> None:
        from robot_pick.app.scene import _prompts

        while True:
            if not self.enabled:
                self._wake.wait()
                self._wake.clear()
                continue
            t0 = time.monotonic()
            if not self.gate.try_background():
                time.sleep(0.2)  # a request has the arm/cameras: wait for it
                continue
            self._wake.clear()  # wake-ups from before this look are handled by it
            try:
                self.tools._look(_prompts(self.tools.cfg, self.look_for))
                self.count += 1
                self.last_ms, self.last_at, self.error = round((time.monotonic() - t0) * 1000), time.time(), None
            except Exception as e:  # station away, camera unplugged...: report and retry, do not die
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.gate.lock.release()
            if self.error:
                pause = 2.0
            elif self.interval_s:
                pause = self.interval_s - (time.monotonic() - t0)
            else:
                pause = 0.05  # as fast as it can, but let a waiting request in first
            self._wake.wait(max(0.05, pause))
            self._wake.clear()


def make_server(tools, port: int) -> ThreadingHTTPServer:
    gate = Gate()
    autolook = AutoLook(tools, gate)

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
                                 "busy": gate.tool is not None, "running": gate.tool,
                                 "frame": tools.last_frame, "n_looks": tools.n_looks,
                                 "awaiting_go": tools.awaiting_go, "autolook": autolook.state()})
            elif path == "/":
                self._send(200, HELP.encode(), "text/plain; charset=utf-8")
            elif path == "/tools":
                self._json(200, TOOL_SPECS)
            elif path == "/objects":
                with gate.request("objects"):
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
            if path == "/autolook":
                try:
                    n = int(self.headers.get("content-length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(body, dict) or "enabled" not in body:
                        raise ValueError('send {"enabled": true|false, "interval_s": seconds|null}')
                    st = autolook.set(body["enabled"], body.get("interval_s"), body.get("look_for"))
                except ValueError as e:
                    self._json(400, {"ok": False, "error": str(e)})
                    return
                print(f"\n[api] autolook {'on' if st['enabled'] else 'off'}"
                      + (f", every {st['interval_s']} s" if st["interval_s"] else ", as fast as it can" if st["enabled"] else ""))
                self._json(200, {"ok": True, **st})
                return
            if path in ("/rerun", "/reset"):
                print(f"\n[api] {path}")
                with gate.request(path):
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
            with gate.request(name):
                result = tools.call(name, args)
            print(f"[api] {name} -> {json.dumps(result, default=str)[:300]}")
            # 404 for an unknown tool; otherwise 200 with ok true/false (a failed pick is an answer, not an error)
            self._json(404 if name not in {t["name"] for t in TOOL_SPECS} else 200, result)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.autolook = autolook  # for tests and shutdown
    return httpd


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
        httpd.autolook.set(False)
        httpd.server_close()
        tools.close()
    return 0
