"""scripts/demo_ui.py offline: a fake robot-pick (real input() 'go' prompts through the pipe, Ctrl+C during a 'move'
holds and goes on like SafeArm) and a fake arm API on a free port. Nothing reaches the real arm or :8020."""
import importlib.util
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("demo_ui", Path(__file__).resolve().parent.parent / "scripts" / "demo_ui.py")
demo_ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo_ui)

FAKE = textwrap.dedent("""
    import os, sys, time
    ev = open(sys.argv[1], "a")
    def log(m): ev.write(f"{time.time():.3f} {m}\\n"); ev.flush()
    log("start " + sys.argv[2])
    for i in range(int(os.environ.get("FAKE_MOVES", "3"))):
        print(f"=== item {i} ===")
        if input("Type 'go' to move the REAL arm (anything else cancels): ").strip() != "go":
            continue
        log("moving")
        try:
            time.sleep(float(os.environ.get("FAKE_MOVE_S", "0.05")))
        except KeyboardInterrupt:
            log("held"); print("  HOLD sent")  # the task goes on to its next move, as SafeArm's Ctrl+C does
    print("task finished in 1 s")
    log("exit 0")
""")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    events = tmp_path / "events.log"
    events.touch()
    holds = []

    class Hold(BaseHTTPRequestHandler):
        def do_POST(self):
            holds.append(self.path)
            self.send_response(200)
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    monkeypatch.setattr(demo_ui, "other_robot_pick", lambda: "")  # a real run on this machine must not decide the test
    srv = HTTPServer(("127.0.0.1", 0), Hold)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    runner = demo_ui.Runner([sys.executable, str(fake), str(events)], f"http://127.0.0.1:{srv.server_port}/hold", None)
    yield runner, events, holds, monkeypatch
    if runner.proc and runner.proc.poll() is None:
        runner.proc.kill()
    srv.shutdown()


def _wait(cond, timeout=20.0):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_each_go_prompt_gets_one_answer_and_tea_runs_both(setup):
    runner, events, holds, mp = setup
    assert runner.start("tea")[0] == 200
    assert runner.start("berries")[0] == 409  # one run at a time
    assert _wait(lambda: not runner.status()["running"])
    ev = events.read_text().splitlines()
    assert [e.split()[1:] for e in ev if "start" in e] == [["start", "task"], ["start", "teabag"]]
    assert sum("moving" in e for e in ev) == 6 and runner.status()["gos"] == 6
    assert "finished" in runner.status()["result"] and holds == []


def test_stop_mid_move_holds_ends_the_run_and_skips_the_tea(setup):
    runner, events, holds, mp = setup
    mp.setenv("FAKE_MOVE_S", "2")
    runner.start("tea")
    assert _wait(lambda: events.read_text().strip().endswith("moving"))
    t_stop = time.time()
    assert "SIGINT sent" in runner.stop()
    assert _wait(lambda: not runner.status()["running"])
    assert _wait(lambda: len(holds) == 2)  # at STOP and once more after the command ended
    ev = events.read_text().splitlines()
    assert any(e.endswith("held") for e in ev)
    assert not [e for e in ev if e.endswith("moving") and float(e.split()[0]) > t_stop]  # no 'go' after STOP
    assert not any("teabag" in e for e in ev) and "STOPPED" in runner.status()["result"]


def test_stop_when_idle_still_holds(setup):
    runner, events, holds, mp = setup
    assert "no command running" in runner.stop() and len(holds) == 1


def test_another_real_run_asks_first_and_force_starts(setup):
    runner, events, holds, mp = setup
    mp.setattr(demo_ui, "other_robot_pick", lambda: "123 robot-pick task blueberry --real")
    code, msg = runner.start("berries")
    assert code == 428 and "123 robot-pick task" in msg and not runner.status()["running"]
    assert runner.start("berries", force=True)[0] == 200
    assert _wait(lambda: not runner.status()["running"]) and "finished" in runner.status()["result"]
