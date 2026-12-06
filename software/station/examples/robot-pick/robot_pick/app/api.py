"""Local HTTP API over the robot tools (agent/tools.py). Standard library only.

  GET  /              this help
  GET  /status        mode (real or simulated), detector, what the jaws hold, the last frame
  GET  /model         which models: detector (backend, weights, device), depth net, Claude; loaded or not
  GET  /model/progress  loading the cameras and models: state, percent, stage, seconds left, every stage
  POST /model/load    start loading now, in the background (serve does it at startup unless --no-preload)
  GET  /motion/path   the current planned arm path (tool-point polyline + joint waypoints, BASE frame,
                      metres) and the last ones, with their status (planned, moving, reached, blocked...)
  GET  /work-area     the work-area sphere from the Station's station.yaml (centre, radius), or null
  GET  /robots        the robot profiles (config.yaml robots:): active, arm connected and calibrated,
                      which camera calibration files exist
  POST /robot         {"name": "elrobot-7v4"}: switch to that robot (its arm, cameras, calibration, memory)
  GET  /tools         the tool list: names, descriptions, JSON input schemas
  POST /tools/<name>  run one tool; body = its JSON arguments ({} when it takes none)
  POST /rerun         open the Rerun 3D viewer on this computer: point cloud, objects, live arm twin
  POST /reset         forget all objects and observations, clear the 3D view (the arm does not move)
  POST /autolook      {"enabled": true, "interval_s": 1.0 | null, "look_for": [...]}: look again and again
                      from where the arm is (never moves it); interval null = as fast as it can.
                      {"enabled": false} stops. Tool calls always go first.
  POST /chat          {"message": "pick the red strawberry"}: Claude runs the tools until it is done;
                      returns {"reply", "events"}. One message at a time.
  GET  /chat          the conversation so far, with each tool step (the page polls it while Claude works)
  POST /chat/reset    start a new conversation
  POST /stop          hold the arm where it is, stop the chat, refuse every move until the next request
  GET  /objects       the object memory (same as find_objects with query "")
  GET  /frame.jpg     the last annotated camera frame of this run (both cameras, labels); 404 before the first look
  GET  /depth.jpg     the last depth map in colour (near red, far blue, no depth black)
  GET  /anaglyph.jpg  the last rectified pair overlaid: left in blue, right in red

Only 127.0.0.1. Browsers may call it only from a page served by this machine (localhost / 127.0.0.1 /
[::1], any port: the station viewer's Robot Pick page); any other web page gets 403, so a site open in
the browser cannot drive the arm. curl and scripts send no Origin and are allowed. One tool runs at a
time (there is one arm). Real moves ask for 'go' in the terminal running the server (the request
waits until the operator answers), unless it was started with --auto: then they run without asking.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from robot_pick.agent.tools import TOOL_SPECS
from robot_pick.app.models import describe_models

HELP = __doc__
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
IMAGES = {  # path -> RobotTools attribute with this run's latest file. Pictures of an earlier run are never
    "/frame.jpg": "last_frame",  # served: they looked current while every new look was failing.
    "/depth.jpg": "last_depth",
    "/anaglyph.jpg": "last_anaglyph",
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


class Chat:
    """The chat box: one conversation with Claude (agent/agent.py) over the same tools. The agent starts
    on the first message (it needs Claude credentials); events are what the page shows."""

    def __init__(self, tools, make_agent=None):
        self.tools = tools
        self.make_agent = make_agent
        self.agent = None
        self.events: list[dict] = []
        self.running = False
        self._m = threading.Lock()

    def _add(self, ev: dict) -> None:
        ev = {**ev, "at": time.time()}
        if ev.get("kind") == "tool" and not ev.get("running") and self.events and self.events[-1].get("running"):
            self.events[-1] = ev  # the finished step replaces its 'running' line
        else:
            self.events.append(ev)

    def state(self) -> dict:
        return {"running": self.running, "events": list(self.events)}

    def reset(self) -> dict:
        if self.running:
            return {"ok": False, "error": "Claude is still working on the last message: Stop it first"}
        self.agent, self.events = None, []
        return {"ok": True}

    def cancel(self) -> None:
        if self.agent is not None:
            self.agent.cancelled = True

    def send(self, message: str) -> dict:
        with self._m:
            if self.running:
                return {"ok": False, "error": "Claude is still working on the last message"}
            self.running = True
        try:
            self._add({"kind": "user", "text": message})
            if self.agent is None:
                try:
                    if self.make_agent is not None:
                        self.agent = self.make_agent(self.tools, on_event=self._add)
                    else:
                        from robot_pick.agent.agent import Agent

                        self.agent = Agent(self.tools, on_event=self._add)
                except Exception as e:
                    err = (f"Claude is not available ({type(e).__name__}: {e}). Set ANTHROPIC_API_KEY (or run "
                           "`ant auth login`) in the terminal, then restart `robot-pick serve`.")
                    self._add({"kind": "error", "text": err})
                    return {"ok": False, "error": err, **self.state()}
            self.agent.cancelled = False
            try:
                reply = self.agent.send(message)
            except Exception as e:  # API errors (auth, rate limit, network): say so in the chat, keep serving
                status = getattr(e, "status_code", None)
                err = f"Claude API error{f' {status}' if status else ''}: {getattr(e, 'message', None) or e}"
                if self.agent.messages and self.agent.messages[-1]["role"] == "user" \
                        and self.agent.messages[-1]["content"] == message:
                    self.agent.messages.pop()  # never sent: keep the conversation valid for the next message
                self._add({"kind": "error", "text": err})
                return {"ok": False, "error": err, **self.state()}
            self._add({"kind": "reply", "text": reply})
            return {"ok": True, "reply": reply, **self.state()}
        finally:
            self.running = False


class Terminal:
    """The 'go' prompts of moves requested over HTTP, answered on the main thread, which is the only
    thread Ctrl+C reaches. So Ctrl+C at a prompt cancels that one move (the server keeps running),
    during a move it sends HOLD (servos keep torque where they are), and only when idle it quits."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()

    def ask(self, prompt: str) -> str:
        """Called on a request thread: waits for the operator's answer typed on the main thread."""
        box = {"done": threading.Event(), "answer": ""}
        self.q.put((prompt, box))
        box["done"].wait()
        return box["answer"]

    def run(self, tools, *, inp=input, out=print, idle=None) -> None:
        """Answer prompts until Ctrl+C (or end of input) arrives while nothing is waiting or moving.
        idle: called every 0.2 s with nothing to answer (tests raise KeyboardInterrupt there)."""
        pending = None
        while True:
            try:
                if pending is None:
                    try:
                        pending = self.q.get(timeout=0.2)
                    except queue.Empty:
                        if idle is not None:
                            idle()
                        continue
                prompt, box = pending
                box["answer"] = inp(prompt)
                box["done"].set()
                pending = None
            except (KeyboardInterrupt, EOFError) as e:
                safe = tools._safe
                if pending is not None:
                    pending[1]["answer"] = ""
                    pending[1]["done"].set()
                    pending = None
                    out("\n  cancelled: the arm stays where it is (Ctrl+C again, when nothing waits, quits)")
                    if isinstance(e, EOFError):
                        return
                elif safe is not None and safe.moving:
                    try:
                        out(f"\n  HOLD sent: {safe.arm.hold()} (torque stays on)")
                    except Exception as err:
                        out(f"\n  HOLD FAILED: {err}: use `uv run robot-pick arm-hold` now")
                else:
                    return


def make_server(tools, port: int, make_agent=None) -> ThreadingHTTPServer:
    """make_agent(tools, on_event=...) -> an Agent (tests pass a fake; default: Claude)."""
    gate = Gate()
    autolook = AutoLook(tools, gate)
    chat = Chat(tools, make_agent)

    def clear_stop() -> None:  # a new operator request ends a Stop
        if tools._safe is not None:
            tools._safe.stopped = False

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
            if path == "/model/progress":
                self._json(200, {"ok": True, **tools.loading.snapshot()})
            elif path == "/model":
                prog = tools.loading.snapshot()
                self._json(200, {"ok": True, "state": prog["state"], "percent": prog["percent"],
                                 **describe_models(tools.cfg, tools.backend, tools._scene, chat.agent)})
            elif path == "/motion/path":
                safe = tools._safe
                paths = [dict(p) for p in list(safe.paths)] if safe is not None else []
                self._json(200, {"ok": True, "frame": "BASE", "units": "m", "real": tools.real,
                                 "current": paths[-1] if paths else None, "recent": paths[:-1],
                                 "work_area": tools.work_area.to_json() if tools.work_area else None})
            elif path == "/work-area":
                wa = tools.work_area
                self._json(200, {"ok": True, "work_area": wa.to_json() if wa else None,
                                 **({} if wa else {"note": "no work-area in station.yaml: only the workspace box applies"})})
            elif path == "/robots":
                self._json(200, tools.robots())
            elif path == "/status":
                self._json(200, {"ok": True, "real": tools.real,
                                 "robot": tools.cfg.get("robot"), "arm_id": tools.cfg["arm_api"]["arm_id"],
                                 "backend": tools.backend or tools.cfg["detect"]["backend"],
                                 "holding": tools.held["label"] if tools.held else None,
                                 "busy": gate.tool is not None, "running": gate.tool,
                                 "frame": tools.last_frame, "n_looks": tools.n_looks,
                                 "awaiting_go": tools.awaiting_go, "autolook": autolook.state(),
                                 "auto": bool(tools.auto), "chat_running": chat.running,
                                 "stopped": bool(tools._safe is not None and tools._safe.stopped),
                                 "models": tools.loading.state})
            elif path == "/chat":
                self._json(200, {"ok": True, **chat.state()})
            elif path == "/":
                self._send(200, HELP.encode(), "text/plain; charset=utf-8")
            elif path == "/tools":
                self._json(200, TOOL_SPECS)
            elif path == "/objects":
                with gate.request("objects"):
                    self._json(200, tools.call("find_objects", {"query": ""}))
            elif path in IMAGES:
                f = getattr(tools, IMAGES[path], None)
                if f and Path(f).exists():
                    self._send(200, Path(f).read_bytes(), "image/jpeg")
                else:
                    self._json(404, {"ok": False, "error": "no picture in this run yet: POST /tools/look"})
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
            if path == "/robot":
                try:
                    n = int(self.headers.get("content-length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    name = body.get("name") if isinstance(body, dict) else None
                except ValueError:
                    name = None
                if not isinstance(name, str) or not name:
                    self._json(400, {"ok": False, "error": 'send {"name": "<robot>"}; GET /robots lists them'})
                    return
                if chat.running:
                    self._json(409, {"ok": False, "error": "Claude is still working: Stop it first"})
                    return
                print(f"\n[api] switch robot -> {name}")
                was = autolook.enabled
                autolook.set(False)
                with gate.request("robot"):
                    result = tools.switch_robot(name, preload=getattr(httpd, "preload", True))
                    if result.get("ok"):
                        chat.reset()  # the conversation was about the other robot's table
                print(f"[api] robot -> {result}")
                if was and result.get("ok"):
                    autolook.set(True, autolook.interval_s, autolook.look_for)
                self._json(200 if result.get("ok") else 409, result)
                return
            if path == "/model/load":
                self._json(200, {"ok": True, **tools.load_models(wait=False)})
                return
            if path == "/stop":  # never waits for the gate: it must reach the arm while a tool runs
                print("\n[api] STOP")
                chat.cancel()
                result = tools.safe.stop()
                print(f"[api] STOP -> {result}")
                self._json(200, result)
                return
            if path == "/chat/reset":
                self._json(200, chat.reset())
                return
            if path == "/chat":
                try:
                    n = int(self.headers.get("content-length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    message = str(body.get("message", "")).strip() if isinstance(body, dict) else ""
                except ValueError:
                    message = ""
                if not message:
                    self._json(400, {"ok": False, "error": 'send {"message": "pick the red strawberry"}'})
                    return
                if chat.running:
                    self._json(409, {"ok": False, "error": "Claude is still working on the last message"})
                    return
                print(f"\n[api] chat: {message}")
                with gate.request("chat"):
                    clear_stop()
                    result = chat.send(message)
                print(f"[api] chat -> {result.get('reply') or result.get('error')}")
                self._json(200, result)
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
                clear_stop()
                result = tools.call(name, args)
            print(f"[api] {name} -> {json.dumps(result, default=str)[:300]}")
            # 404 for an unknown tool; otherwise 200 with ok true/false (a failed pick is an answer, not an error)
            self._json(404 if name not in {t["name"] for t in TOOL_SPECS} else 200, result)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.autolook = autolook  # for tests and shutdown
    httpd.chat = chat
    return httpd


def cmd_serve(cfg: dict, args) -> int:
    from robot_pick.agent.tools import RobotTools

    tools = RobotTools(cfg, real=args.real, backend=args.backend)
    tools.auto = bool(getattr(args, "auto", False)) and args.real
    terminal = Terminal()
    tools.confirm_fn = terminal.ask
    httpd = make_server(tools, args.port)
    httpd.preload = not getattr(args, "no_preload", False)
    if cfg.get("robots"):
        print(f"robot {cfg['robot']}: arm {cfg['arm_api']['arm_id']}, calibration {cfg['calib_dir']} "
              "(GET /robots, POST /robot switches)")
    if not getattr(args, "no_preload", False):
        tools.load_models(wait=False)  # cameras, depth net, detector: GET /model/progress shows how far
    if tools.auto:
        mode = "REAL arm, AUTO: moves run WITHOUT asking (the page's Stop button or Ctrl+C here holds the arm)"
    elif args.real:
        mode = "REAL arm: every move asks for 'go' here"
    else:
        mode = "SIMULATED motion (twin); cameras are real"
    print(f"robot tools API on http://127.0.0.1:{args.port}  ({mode})\n"
          f"  curl http://127.0.0.1:{args.port}/tools\n"
          f"  curl -X POST http://127.0.0.1:{args.port}/tools/find_objects -d '{{\"query\": \"red ball\"}}'\n"
          "Ctrl+C at a 'go' prompt cancels that move; during a move it holds the arm; when idle it quits\n"
          "(the servos keep their torque either way).")
    server = threading.Thread(target=httpd.serve_forever, daemon=True, name="http")
    server.start()
    try:
        terminal.run(tools)
    finally:
        print("\nstopping: the arm keeps its torque and stays where it is")
        httpd.autolook.set(False)
        httpd.shutdown()
        httpd.server_close()
        tools.close()
    return 0
