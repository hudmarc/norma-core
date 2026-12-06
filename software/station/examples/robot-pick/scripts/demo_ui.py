#!/usr/bin/env python3
"""Demo buttons: one local page (default http://127.0.0.1:8090) that starts the stage demo with one click.

    Demo: berries        robot-pick task blueberry strawberry "red currant" --into cup --scan --real --rerun
    Demo: berries + tea  the same, then (only if it exited 0) robot-pick teabag --into cup --real --rerun
    STOP                 SIGINT to the running command, then POST <arm API>/arms/<id>/hold (also when idle)

Run from the robot-pick directory (the one with .venv/):  OMP_NUM_THREADS=2 python3 scripts/demo_ui.py
Standard library only, so it starts at once and does not load the models itself.

The 'go' confirmations: every real move asks "Type 'go' ...". This page answers exactly one 'go' to each such prompt
it sees on the command's output (it does not pipe `yes go`: a pipe pre-filled with answers cannot be taken back, and
after a Ctrl+C HOLD the task goes on to its next move, whose prompt would read a buffered 'go'). STOP stops the
answers and closes the command's stdin first, so after STOP nothing more is confirmed.
One run at a time; the full output also goes to this terminal and to data/demo_ui/<time>.log.
"""
from __future__ import annotations

import argparse
import codecs
import collections
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROBOT_PICK = Path(__file__).resolve().parent.parent
HOLD_URL = "http://127.0.0.1:8020/api/v1/arms/5B8E113005/hold"
TASK = ["task", "blueberry", "strawberry", "red currant", "--into", "cup", "--scan", "--real", "--rerun"]
TEABAG = ["teabag", "--into", "cup", "--real", "--rerun"]
DEMOS = {
    "berries": ("Demo: berries", [TASK]),
    "tea": ("Demo: berries + tea", [TASK, TEABAG]),
}
STEP_PREFIXES = ("=== ", "--- ", "put into", "check:", "task finished", "task stopped", "tea bag", "Traceback",
                 "KeyboardInterrupt", "HOLD")
GO_PROMPT = "Type 'go'"
THREAD_ENV = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"}


def default_exe() -> list[str]:
    venv = ROBOT_PICK / ".venv" / "bin" / "robot-pick"
    return [str(venv)] if venv.is_file() else ["uv", "run", "robot-pick"]


class Runner:
    """Runs one demo (a chain of robot-pick commands) at a time and keeps what the page shows."""

    def __init__(self, exe: list[str], hold_url: str, log_dir: Path | None):
        self.exe, self.hold_url, self.log_dir = exe, hold_url, log_dir
        self.lock = threading.RLock()
        self.demo: str | None = None  # the running demo's key
        self.proc: subprocess.Popen | None = None
        self.stop_requested = False
        self.step = ""
        self.command = ""
        self.lines: collections.deque[str] = collections.deque(maxlen=15)
        self.partial = ""  # the output line still being written (a 'go' prompt has no newline)
        self.answered_upto = 0  # where in self.partial the last answered prompt ended
        self.gos = 0
        self.result = "idle"
        self.stop_msg = ""
        self.t0 = 0.0
        self.log = None
        self.reaper: threading.Thread | None = None

    # -- state for the page -------------------------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            lines = list(self.lines) + ([self.partial] if self.partial else [])
            return {"running": self.demo is not None, "demo": self.demo,
                    "label": DEMOS[self.demo][0] if self.demo else "", "command": self.command, "step": self.step,
                    "elapsed_s": round(time.time() - self.t0) if self.demo else None, "gos": self.gos,
                    "result": self.result, "stop": self.stop_msg, "lines": lines[-15:],
                    "pid": self.proc.pid if self.proc and self.proc.poll() is None else None}

    def _emit(self, line: str) -> None:
        """A finished output line: to the page, this terminal and the log file."""
        self.lines.append(line)
        s = line.strip()
        if s.startswith(STEP_PREFIXES):
            self.step = s
        print(line, flush=True)
        if self.log:
            self.log.write(line + "\n")
            self.log.flush()

    def _note(self, msg: str) -> None:
        with self.lock:
            self._emit(f"[demo-ui] {msg}")

    # -- start --------------------------------------------------------------------------------
    def start(self, demo: str, force: bool = False) -> tuple[int, str]:
        if demo not in DEMOS:
            return 404, f"no demo {demo!r}"
        with self.lock:
            if self.demo is not None:
                return 409, f"already running: {DEMOS[self.demo][0]}"
            other = "" if force else other_robot_pick()
            if other:
                return 428, f"another REAL robot-pick command seems to be running:\n{other}"
            self.demo, self.stop_requested, self.stop_msg = demo, False, ""
            self.lines.clear()
            self.partial, self.answered_upto, self.gos = "", 0, 0
            self.step, self.result, self.t0 = "starting", "running", time.time()
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                self.log = open(self.log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{demo}.log", "w")
        threading.Thread(target=self._run, args=(demo,), daemon=True).start()
        return 200, f"started {DEMOS[demo][0]}"

    def _run(self, demo: str) -> None:
        label, chain = DEMOS[demo]
        result = f"{label}: finished in {{}} s"
        try:
            for i, args in enumerate(chain):
                if self.stop_requested:
                    break
                rc = self._run_one(args, f"{i + 1}/{len(chain)}")
                if self.stop_requested:
                    result = f"{label}: STOPPED after {{}} s"
                    break
                if rc != 0:
                    rest = f": {' and '.join(a[0] for a in chain[i + 1:])} not started" if i + 1 < len(chain) else ""
                    result = f"{label}: '{args[0]}' exited {rc}{rest} ({{}} s)"
                    break
        except Exception as e:  # the page must come back to idle whatever happened
            result = f"{label}: demo-ui error {e!r} ({{}} s)"
        finally:
            with self.lock:
                self.result = result.format(round(time.time() - self.t0))
                self._emit(f"[demo-ui] {self.result}")
                self.demo, self.proc, self.command = None, None, ""
                if self.log:
                    self.log.close()
                    self.log = None

    def _run_one(self, args: list[str], which: str) -> int:
        cmd = self.exe + args
        env = {**os.environ, **THREAD_ENV, "PYTHONUNBUFFERED": "1"}
        with self.lock:
            if self.stop_requested:
                return -1
            self.command = f"{which}: robot-pick {' '.join(shlex.quote(a) for a in args)}"
            self._emit(f"[demo-ui] {self.command}   (exe {' '.join(self.exe)}, cwd {ROBOT_PICK})")
            # own session: SIGINT goes to the command's whole group (uv and its python too); the Rerun viewer
            # robot-pick may start is detached already (viz.init)
            self.proc = p = subprocess.Popen(cmd, cwd=ROBOT_PICK, env=env, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        fd = p.stdout.fileno()
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            ready = select.select([fd], [], [], 0.5)[0]
            if not ready:
                if p.poll() is not None:
                    break
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            self._feed(dec.decode(chunk), p)
        rc = p.wait()
        with self.lock:
            if self.partial:
                self._emit(self.partial)
            self.partial, self.answered_upto = "", 0
            self._emit(f"[demo-ui] exit code {rc}")
        try:
            p.stdin.close()
        except OSError:
            pass
        return rc

    def _feed(self, text: str, p: subprocess.Popen) -> None:
        with self.lock:
            parts = text.replace("\r\n", "\n").split("\n")
            for j, part in enumerate(parts):
                if "\r" in part:  # progress bars redraw the line
                    self.partial, self.answered_upto = "", 0
                    part = part.rsplit("\r", 1)[1]
                self.partial += part
                if j < len(parts) - 1:
                    self._emit(self.partial)
                    self.partial, self.answered_upto = "", 0
            # the unfinished line: a 'go' prompt waits there for its answer (input() flushes it)
            if GO_PROMPT in self.partial[self.answered_upto:]:
                if self.stop_requested:
                    return
                try:
                    p.stdin.write(b"go\n")
                    p.stdin.flush()
                except (OSError, ValueError) as e:
                    self._emit(f"[demo-ui] could not answer 'go': {e}")
                    return
                self.gos += 1
                self.partial += "go"
                self.answered_upto = len(self.partial)

    # -- stop ---------------------------------------------------------------------------------
    def stop(self) -> str:
        with self.lock:
            self.stop_requested = True  # no more 'go' answers, no next command in the chain
            p = self.proc
            alive = p is not None and p.poll() is None
            if alive:
                try:
                    p.stdin.close()  # a prompt now reads EOF: nothing more is confirmed
                except OSError:
                    pass
        msgs = []
        if alive:
            try:
                os.killpg(p.pid, signal.SIGINT)
                msgs.append(f"SIGINT sent to pid {p.pid}")
            except (ProcessLookupError, PermissionError) as e:
                msgs.append(f"SIGINT: {e}")
        else:
            msgs.append("no command running")
        msgs.append(self.post_hold())
        msg = "; ".join(msgs)
        with self.lock:
            self.stop_msg = time.strftime("%H:%M:%S ") + msg
        self._note("STOP: " + msg)
        if alive:
            self.reaper = threading.Thread(target=self._reap, args=(p,), daemon=True)
            self.reaper.start()
        return msg

    def post_hold(self) -> str:
        try:
            req = urllib.request.Request(self.hold_url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=3) as r:
                return f"HOLD ok ({r.status})"
        except Exception as e:
            return f"HOLD FAILED: {e} -- use the 12 V plug / terminal"

    def _reap(self, p: subprocess.Popen) -> None:
        """The command must end: SIGINT again after 3 s, SIGKILL after 6 s; then HOLD once more (a goal that
        reached the arm API after the first HOLD is overwritten too)."""
        for sig, wait in ((signal.SIGINT, 3.0), (signal.SIGKILL, 3.0), (None, 3.0)):
            try:
                p.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                if sig is None:
                    break
                self._note(f"pid {p.pid} still running: sending {sig.name}")
                try:
                    os.killpg(p.pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
        self._note(f"after STOP: command {'ended' if p.poll() is not None else 'STILL RUNNING'}; "
                   f"second {self.post_hold()}")


def other_robot_pick() -> str:
    """REAL robot-pick motion commands started elsewhere (a terminal), 'pid command' per line: two drivers on one arm
    is worse than none. A warning only: the page lets the operator start anyway (a shell line that merely mentions
    such a command matches too)."""
    try:
        out = subprocess.run(["pgrep", "-lf", r"robot-pick (task|teabag|pick|arm-goto|arm-gripper) .*--real"],
                             capture_output=True, text=True, timeout=3).stdout.splitlines()
    except Exception:
        return ""
    return "\n".join(x[:160] for x in out if x.split(" ", 1)[0] != str(os.getpid()))


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>robot-pick demo</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{font-family:-apple-system,Helvetica,sans-serif;background:#111;color:#eee;margin:24px}
.row{display:flex;gap:24px;flex-wrap:wrap}
button{font-size:34px;font-weight:600;border:0;border-radius:14px;padding:38px 30px;cursor:pointer;flex:1;min-width:280px}
.demo{background:#2e7d32;color:#fff}.demo:disabled{background:#444;color:#888;cursor:not-allowed}
#stop{background:#c62828;color:#fff;font-size:52px;width:100%;margin-top:24px;padding:46px}
#stop:active{background:#8e0000}
#status{font-size:26px;margin:24px 0 6px}#step{font-size:22px;color:#ffd54f;min-height:28px}
#stopmsg{font-size:16px;color:#ef9a9a;min-height:20px;margin-top:6px}
pre{background:#000;color:#cfc;padding:12px;font-size:14px;white-space:pre-wrap;word-break:break-all;min-height:16em}
.small{color:#888;font-size:13px}
</style></head><body>
<div class=row>
<button class=demo id=b-berries onclick="run('berries')">Demo: berries</button>
<button class=demo id=b-tea onclick="run('tea')">Demo: berries + tea</button>
</div>
<button id=stop onclick="stop()">STOP</button>
<div id=status>...</div><div id=step></div><div id=stopmsg></div>
<pre id=out></pre>
<div class=small>__EXE__ &middot; hold: __HOLD__</div>
<script>
const H={'X-Demo-UI':'1'};
async function run(d){
  const label=document.getElementById('b-'+d).textContent;
  if(!confirm('Start "'+label+'" on the REAL arm?'))return;
  let r=await fetch('/run/'+d,{method:'POST',headers:H});let j=await r.json();
  if(r.status==428&&confirm(j.message+'\\n\\nStart anyway?')){
    r=await fetch('/run/'+d+'?force=1',{method:'POST',headers:H});j=await r.json();}
  else if(r.status==428){poll();return;}
  if(!r.ok)alert(j.message);poll();
}
async function stop(){
  document.getElementById('stopmsg').textContent='STOP sent...';
  const r=await fetch('/stop',{method:'POST',headers:H});const j=await r.json();
  document.getElementById('stopmsg').textContent=j.message;poll();
}
async function poll(){
  try{
    const s=await (await fetch('/status')).json();
    for(const b of document.querySelectorAll('.demo'))b.disabled=s.running;
    document.getElementById('status').textContent=s.running?
      ('RUNNING: '+s.label+'  ('+s.elapsed_s+' s, '+s.gos+' go)  '+s.command):('IDLE  -  last: '+s.result);
    document.getElementById('step').textContent=s.running?s.step:'';
    if(s.stop)document.getElementById('stopmsg').textContent=s.stop;
    document.getElementById('out').textContent=s.lines.join('\\n');
  }catch(e){document.getElementById('status').textContent='demo-ui server not reachable';
    for(const b of document.querySelectorAll('.demo'))b.disabled=true;}
}
setInterval(poll,500);poll();
</script></body></html>"""


def make_handler(runner: Runner, page: bytes, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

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

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self._json(403, {"message": "bad host"})
            if self.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path.startswith("/status"):
                return self._json(200, runner.status())
            return self._json(404, {"message": "not found"})

        def do_POST(self):
            # a custom header: another web page open in this browser cannot send it (no CORS), so it cannot press
            # these buttons; the Host check keeps DNS rebinding out
            if self.headers.get("Host") not in hosts or self.headers.get("X-Demo-UI") != "1":
                return self._json(403, {"message": "forbidden"})
            if self.path == "/stop":
                return self._json(200, {"message": runner.stop()})
            if self.path.startswith("/run/"):
                name, _, query = self.path[len("/run/"):].partition("?")
                code, msg = runner.start(name, force=query == "force=1")
                return self._json(code, {"message": msg})
            return self._json(404, {"message": "not found"})

        def log_message(self, *a):
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--exe", default=None,
                    help="the robot-pick command (default: .venv/bin/robot-pick here, else 'uv run robot-pick'); "
                         "tests give a fake")
    ap.add_argument("--hold-url", default=HOLD_URL, help=f"STOP posts here (default {HOLD_URL})")
    ap.add_argument("--no-log", action="store_true", help="no data/demo_ui/*.log files")
    args = ap.parse_args(argv)
    exe = shlex.split(args.exe) if args.exe else default_exe()
    runner = Runner(exe, args.hold_url, None if args.no_log else ROBOT_PICK / "data" / "demo_ui")
    page = PAGE.replace("__EXE__", " ".join(exe)).replace("__HOLD__", args.hold_url).encode()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runner, page, args.port))
    print(f"demo-ui: http://127.0.0.1:{args.port}\n  robot-pick dir: {ROBOT_PICK}\n  exe: {' '.join(exe)}\n"
          f"  STOP posts: {args.hold_url}\n  Ctrl+C here: STOP (SIGINT + HOLD) if a demo runs, then quit", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if runner.demo is not None:  # Ctrl+C here no longer reaches the command: do what STOP does
            print("demo-ui: quitting while a demo runs -> STOP: " + runner.stop(), flush=True)
            if runner.reaper is not None:
                runner.reaper.join(timeout=12)  # the command ends (SIGINT, then SIGKILL) and the second HOLD
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
