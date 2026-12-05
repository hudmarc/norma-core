"""Local HTTP API over the robot tools (agent/tools.py). Standard library only.

  GET  /              this help
  GET  /tools         the tool list: names, descriptions, JSON input schemas
  POST /tools/<name>  run one tool; body = its JSON arguments ({} when it takes none)
  GET  /objects       the object memory (same as find_objects with query "")
  GET  /frame.jpg     the last annotated camera frame (both cameras, labels)

Only 127.0.0.1. One tool runs at a time (there is one arm). Real moves still ask for 'go' in the terminal
running the server: the request waits until the operator answers.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from robot_pick.agent.tools import TOOL_SPECS

HELP = __doc__


def make_server(tools, port: int) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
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

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, HELP.encode(), "text/plain; charset=utf-8")
            elif path == "/tools":
                self._json(200, TOOL_SPECS)
            elif path == "/objects":
                with lock:
                    self._json(200, tools.call("find_objects", {"query": ""}))
            elif path == "/frame.jpg":
                f = tools.last_frame or str(Path(__file__).resolve().parents[2] / "data" / "observe_last.jpg")
                if Path(f).exists():
                    self._send(200, Path(f).read_bytes(), "image/jpeg")
                else:
                    self._json(404, {"ok": False, "error": "no frame yet: POST /tools/refresh_view"})
            else:
                self._json(404, {"ok": False, "error": f"no {path}; see GET /"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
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
