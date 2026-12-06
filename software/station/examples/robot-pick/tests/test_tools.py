"""Robot tools without hardware: object memory in RAM, no cameras, no arm, a fake Claude."""
import json
import threading
import time
import urllib.request
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_pick.agent.tools import TOOL_SPECS, RobotTools, position_hint
from robot_pick.app.cli import load_config
from robot_pick.memory.db import ObjectDB
from robot_pick.perception.objects import ObjectObs

CFG = load_config()


def _obs(label, x, y, colour="red", size=(0.04, 0.035, 0.03), yaw=0.0):
    return ObjectObs(label, 0.8, (0, 0, 1, 1), np.array([x, y, size[2] / 2]), size[2], size, yaw,
                     (0.0, 200.0, 200.0), colour, 500)


@pytest.fixture
def tools():
    db = ObjectDB(":memory:")
    db.record([_obs("ball", 0.12, 0.02), _obs("cube", 0.25, 0.0, colour="blue"),
               _obs("cup", 0.13, -0.04, colour="green", size=(0.09, 0.09, 0.08))])
    return RobotTools(CFG, db=db, live=False)


def test_specs_are_strict_ready():
    for t in TOOL_SPECS:
        s = t["input_schema"]
        assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"]), t["name"]
        for p in s["properties"].values():  # no tool takes a position
            assert p["type"] in ("string", "integer", "array")


def test_find_objects_and_hints(tools):
    r = tools.call("find_objects", {"query": "red ball"})
    assert r["ok"] and [o["label"] for o in r["objects"]] == ["ball"]
    o = r["objects"][0]
    assert o["status"] == "present" and o["colour"] == "red" and "reachable" not in o
    assert "left" in o["position_hint"] and "reach" not in o["position_hint"]
    assert len(tools.call("find_objects", {"query": ""})["objects"]) == 3
    assert position_hint(0.25, 0.0) == "25 cm out, straight ahead"  # no reach verdict: the safety layer decides


def test_plan_grasp_feasible_and_not(tools):
    ids = {o["label"]: o["id"] for o in tools.call("find_objects", {"query": ""})["objects"]}
    ok = tools.call("plan_grasp", {"object_id": ids["ball"]})
    assert ok["feasible"] and ok["plan_id"] in tools.plans
    far = tools.call("plan_grasp", {"object_id": ids["cube"]})  # 19+ cm out: no reach band refuses it
    assert far["feasible"] and far["plan_id"] in tools.plans
    wide = tools.call("plan_grasp", {"object_id": ids["cup"]})
    assert not wide["feasible"] and "wider than the jaws" in wide["reason"]
    assert not tools.call("plan_grasp", {"object_id": 999})["ok"]


def test_bad_calls_do_not_raise(tools):
    assert "unknown tool" in tools.call("fly", {})["error"]
    assert "missing" in tools.call("plan_grasp", {})["error"]
    assert "unexpected" in tools.call("find_objects", {"query": "", "x": 1})["error"]
    assert "no plan" in tools.call("execute", {"plan_id": "nope"})["error"]
    assert "not holding" in tools.call("put_down", {})["error"]


def test_http_api(tools):
    from robot_pick.app.api import make_server

    httpd = make_server(tools, 0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        specs = json.load(urllib.request.urlopen(f"{base}/tools"))
        assert {t["name"] for t in specs} >= {"find_objects", "plan_grasp", "execute"}
        req = urllib.request.Request(f"{base}/tools/find_objects", data=json.dumps({"query": "ball"}).encode(),
                                     method="POST")
        r = json.load(urllib.request.urlopen(req))
        assert r["ok"] and r["objects"][0]["label"] == "ball"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(f"{base}/tools/fly", data=b"{}", method="POST"))
        assert e.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


class FakeClient:
    """Answers like the Messages API: first a find_objects call, then a text reply."""

    def __init__(self):
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=lambda o: o.__dict__)))
        if len(self.requests) == 1:
            return NS(stop_reason="tool_use", content=[
                NS(type="text", text="Looking it up."),
                NS(type="tool_use", id="tu1", name="find_objects", input={"query": "red ball"})])
        return NS(stop_reason="end_turn", content=[NS(type="text", text="The red ball is #1, within reach.")])


def test_agent_loop_runs_tools_and_returns_the_reply(tools):
    from robot_pick.agent.agent import Agent, tools_for_api

    assert all(t["strict"] for t in tools_for_api())
    fake = FakeClient()
    agent = Agent(tools, client=fake, out=lambda *_: None)
    assert agent.send("where is the red ball?") == "The red ball is #1, within reach."
    result_msg = fake.requests[1][-1]
    assert result_msg["role"] == "user" and result_msg["content"][0]["tool_use_id"] == "tu1"
    payload = json.loads(result_msg["content"][0]["content"])
    assert payload["objects"][0]["label"] == "ball" and result_msg["content"][0]["is_error"] is False


def test_api_refuses_foreign_web_pages(tools):
    from robot_pick.app.api import make_server, origin_allowed

    assert origin_allowed(None) and origin_allowed("http://localhost:5173") and origin_allowed("http://127.0.0.1:8889")
    assert origin_allowed("http://[::1]:8889")
    assert not origin_allowed("https://evil.example") and not origin_allowed("http://localhost.evil.example")
    assert not origin_allowed("null")
    httpd = make_server(tools, 0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        ok = urllib.request.urlopen(urllib.request.Request(f"{base}/status", headers={"Origin": "http://localhost:5173"}))
        assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert json.load(ok)["real"] is False
        bad = urllib.request.Request(f"{base}/tools/find_objects", data=b'{"query": ""}', method="POST",
                                     headers={"Origin": "https://evil.example", "content-type": "text/plain"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 403
        pre = urllib.request.Request(f"{base}/tools/execute", method="OPTIONS",
                                     headers={"Origin": "http://localhost:8889"})
        r = urllib.request.urlopen(pre)
        assert r.status == 204 and "content-type" in r.headers["access-control-allow-headers"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_api_rerun_launch_is_local_only(tools, monkeypatch):
    from robot_pick.app.api import make_server

    opened = []
    monkeypatch.setattr(tools, "launch_rerun", lambda: opened.append(1) or {"ok": True, "viewer": "opened"})
    httpd = make_server(tools, 0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"{base}/rerun", data=b"{}", method="POST",
                                     headers={"Origin": "http://localhost:5173", "content-type": "application/json"})
        assert json.load(urllib.request.urlopen(req))["viewer"] == "opened" and opened == [1]
        bad = urllib.request.Request(f"{base}/rerun", data=b"{}", method="POST", headers={"Origin": "https://evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 403 and opened == [1]
    finally:
        httpd.shutdown()
        httpd.server_close()


class FakeSafe:
    def __init__(self, answers):
        self.answers, self.moves, self.recovering = list(answers), [], []

    def move_to(self, T, gripper=None, *, label="", recover=False):
        self.moves.append(label)
        self.recovering.append(recover)
        return {"ok": True} if not self.answers else self.answers.pop(0)


def _fake_look(tools, ids):
    def look(prompts):
        tools.last_frame = "f.jpg"
        return {"objects": [(i, None) for i in ids], "frame": "f.jpg"}
    return look


def test_scan_real_looks_from_every_view_and_returns(tools):
    tools.real = True
    tools._safe = FakeSafe([])
    looks = []
    tools._look = lambda p: looks.append(1) or _fake_look(tools, [1])(p)
    r = tools.call("scan_workspace", {"look_for": ["red ball"]})
    n = len(tools.scan_poses())
    assert r["ok"] and len(looks) == n and all(v["looked"] for v in r["views"])
    assert tools._safe.moves[-1] == "view" and r["back_at_view_pose"]


def test_scan_simulated_looks_once_and_cancel_stops_it(tools):
    tools._safe = FakeSafe([])
    looks = []
    tools._look = lambda p: looks.append(1) or _fake_look(tools, [])(p)
    r = tools.call("scan_workspace", {"look_for": []})
    assert r["simulated"] and len(looks) == 1 and sum(v["looked"] for v in r["views"]) == 1
    tools.real = True  # the operator answers anything but 'go' at the second view: no more views asked
    tools._safe = FakeSafe([{"ok": True}, {"ok": False, "status": "cancelled"}])
    r = tools.call("scan_workspace", {"look_for": []})
    assert [v["looked"] for v in r["views"]] == [True, False] and len(tools._safe.moves) == 3  # 2 views + back


def test_reset_memory_forgets_objects_and_plans(tools):
    oid = tools.call("find_objects", {"query": "ball"})["objects"][0]["id"]
    assert tools.call("plan_grasp", {"object_id": oid})["feasible"]
    r = tools.reset_memory()
    assert r["ok"] and tools.call("find_objects", {"query": ""})["objects"] == [] and not tools.plans
    assert "reset_memory" not in {t["name"] for t in TOOL_SPECS}  # the agent cannot wipe memory


def test_move_waiting_for_go_is_visible_while_the_terminal_asks(tools, monkeypatch):
    import robot_pick.app.scene as scene

    seen = {}

    def terminal(prompt):  # what the operator sees; meanwhile the API's /status must show the move
        seen["during"] = dict(tools.awaiting_go)
        return "go"

    monkeypatch.setattr(scene, "_safe", lambda cfg, real: NS(confirm=terminal, out=lambda m: None))
    safe = tools.safe
    safe.out("[REAL] home: target tool (16.0, 0.0, 6.0) cm")
    assert safe.confirm("Type 'go' to move the REAL arm: ") == "go"
    assert seen["during"]["move"].startswith("[REAL] home") and tools.awaiting_go is None


def _counting_look(tools, ms=20, fail=False):
    calls = []

    def look(prompts):
        calls.append(time.monotonic())
        time.sleep(ms / 1000)
        if fail:
            raise RuntimeError("station not connected")
        tools.n_looks += 1
        return {}
    tools._look = look
    return calls


def test_autolook_paces_stops_and_yields_to_tools(tools):
    from robot_pick.app.api import AutoLook, Gate

    gate = Gate()
    calls = _counting_look(tools)
    al = AutoLook(tools, gate)
    al.set(True)  # as fast as it can
    time.sleep(0.6)
    fast = len(calls)
    assert fast >= 5 and al.state()["count"] >= 5
    al.set(True, interval_s=0.25)
    n0 = len(calls)
    time.sleep(1.0)
    assert 2 <= len(calls) - n0 <= 6  # ~4 in a second at 0.25 s
    t0 = time.monotonic()
    with gate.request("go_home"):  # a tool call gets in within about one look
        assert time.monotonic() - t0 < 0.5
        n1 = len(calls)
        time.sleep(0.3)
        assert len(calls) == n1  # and nothing looks while it holds the arm
    al.set(False)
    time.sleep(0.3)
    n2 = len(calls)
    time.sleep(0.4)
    assert len(calls) == n2


def test_autolook_reports_errors_and_keeps_going(tools):
    from robot_pick.app.api import AutoLook, Gate

    calls = _counting_look(tools, fail=True)
    al = AutoLook(tools, Gate())
    al.set(True)
    time.sleep(0.3)
    assert "station not connected" in al.state()["error"] and al._thread.is_alive() and len(calls) == 1
    al.set(False)
    with pytest.raises(ValueError):
        al.set(True, interval_s=-1)


def test_autolook_endpoint(tools):
    from robot_pick.app.api import make_server

    _counting_look(tools)
    httpd = make_server(tools, 0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(body):
        req = urllib.request.Request(f"{base}/autolook", data=json.dumps(body).encode(), method="POST",
                                     headers={"Origin": "http://localhost:5173", "content-type": "application/json"})
        return json.load(urllib.request.urlopen(req))
    try:
        assert post({"enabled": True, "interval_s": None})["enabled"]
        time.sleep(0.3)
        st = json.load(urllib.request.urlopen(f"{base}/status"))
        assert st["autolook"]["count"] > 0 and st["n_looks"] > 0 and st["busy"] is False  # auto-look is not "busy"
        with pytest.raises(urllib.error.HTTPError) as e:
            post({"interval_s": 1})
        assert e.value.code == 400
        assert post({"enabled": False})["enabled"] is False
    finally:
        httpd.autolook.set(False)
        httpd.shutdown()
        httpd.server_close()


def test_serve_ctrl_c_cancels_a_prompt_holds_a_move_and_quits_only_when_idle():
    """Ctrl+C at a 'go' prompt killed the whole backend mid-pick. Now: Ctrl+C at a prompt cancels that
    move and keeps serving; during a move it sends HOLD; only with nothing waiting or moving it quits."""
    import threading
    from types import SimpleNamespace

    from robot_pick.app.api import Terminal

    term = Terminal()
    holds = []
    safe = SimpleNamespace(moving=False, arm=SimpleNamespace(hold=lambda: holds.append(1) or {"held": True}))
    tools = SimpleNamespace(_safe=safe)
    answers, done = [], threading.Event()
    keys = iter([KeyboardInterrupt, "go"])

    def inp(prompt=""):
        k = next(keys)
        if k is KeyboardInterrupt:
            raise KeyboardInterrupt
        return k

    def requester():
        answers.append(term.ask("first? "))   # Ctrl+C -> cancelled
        answers.append(term.ask("second? "))  # go
        safe.moving = True                     # a move runs: Ctrl+C now must HOLD, not quit
        while not holds:
            threading.Event().wait(0.05)
        safe.moving = False
        done.set()

    def idle():
        if safe.moving and not holds or done.is_set():
            raise KeyboardInterrupt

    t = threading.Thread(target=requester, daemon=True)
    t.start()
    term.run(tools, inp=inp, out=lambda *_: None, idle=idle)
    t.join(2)
    assert answers == ["", "go"] and holds == [1] and done.is_set()


def _serve(tools, make_agent):
    from robot_pick.app.api import make_server

    httpd = make_server(tools, 0, make_agent=make_agent)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    return json.load(urllib.request.urlopen(req))


def test_chat_runs_claude_with_the_tools_and_shows_each_step(tools):
    from robot_pick.agent.agent import Agent

    fake = FakeClient()
    httpd, base = _serve(tools, lambda t, on_event: Agent(t, client=fake, out=lambda *_: None, on_event=on_event))
    try:
        r = _post(f"{base}/chat", {"message": "where is the red ball?"})
        assert r["ok"] and r["reply"] == "The red ball is #1, within reach."
        kinds = [(e["kind"], e.get("name")) for e in r["events"]]
        assert kinds == [("user", None), ("claude", None), ("tool", "find_objects"), ("reply", None)]
        step = r["events"][2]
        assert step["running"] is False and step["ok"] and step["input"] == {"query": "red ball"}
        assert json.load(urllib.request.urlopen(f"{base}/chat"))["events"] == r["events"]
        assert _post(f"{base}/chat/reset", {}) == {"ok": True}
        assert json.load(urllib.request.urlopen(f"{base}/chat"))["events"] == []
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(f"{base}/chat", {"message": "  "})
        assert e.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_chat_without_claude_credentials_says_how_to_fix_it(tools):
    def no_creds(t, on_event):
        raise RuntimeError("no API key")

    httpd, base = _serve(tools, no_creds)
    try:
        r = _post(f"{base}/chat", {"message": "pick the red ball"})
        assert not r["ok"] and "ANTHROPIC_API_KEY" in r["error"]
        assert r["events"][-1]["kind"] == "error"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_stop_cancels_the_chat_and_holds_the_arm(tools):
    """Stop during a tool: the arm is held, the move refused, Claude gets no further tool run, and the
    conversation stays valid for the next message."""
    from robot_pick.agent.agent import Agent
    from robot_pick.app.api import make_server

    class TwoCalls(FakeClient):
        def _create(self, **kw):
            self.requests.append(kw["messages"])
            if len(self.requests) == 1:
                return NS(stop_reason="tool_use", content=[
                    NS(type="tool_use", id="a", name="go_home", input={}),
                    NS(type="tool_use", id="b", name="find_objects", input={"query": ""})])
            return NS(stop_reason="end_turn", content=[NS(type="text", text="ok")])

    held, ran = [], []

    class Safe:
        stopped = False

        def stop(self):
            self.stopped = True
            held.append(True)
            return {"ok": True, "held": {}}

    tools._safe = Safe()
    entered, release = threading.Event(), threading.Event()

    def go_home():  # a move in progress until Stop arrives
        entered.set()
        release.wait(5)
        ran.append("go_home")
        return {"ok": False, "status": "stopped"}

    tools.go_home = go_home
    fake = TwoCalls()
    httpd = make_server(tools, 0, make_agent=lambda t, on_event: Agent(t, client=fake, out=lambda *_: None,
                                                                         on_event=on_event))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        box = {}
        t = threading.Thread(target=lambda: box.update(r=_post(f"{base}/chat", {"message": "go home"})))
        t.start()
        assert entered.wait(5)
        assert json.load(urllib.request.urlopen(f"{base}/status"))["chat_running"] is True
        assert _post(f"{base}/stop", {})["ok"] and held == [True]
        release.set()
        t.join(5)
        assert box["r"]["reply"] == "Stopped: the arm is held where it is."
        last = fake.requests[0][-1]["content"]  # find_objects never ran, but got a result
        assert [c["tool_use_id"] for c in last] == ["a", "b"] and "stopped by the operator" in last[1]["content"]
        assert ran == ["go_home"]
        assert _post(f"{base}/chat", {"message": "again"})["ok"]  # next message: valid conversation, stop cleared
        assert tools._safe.stopped is False
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- model loading, which model, motion path, work area ------------------------------------------

class SlowScene:
    """Stands in for app/scene.Scene: goes through the stages, waits for `release`."""
    release = None

    def __init__(self, cfg, *, backend=None, live=True, progress=None):
        for name in ("arm", "hand_eye", "depth", "detector"):
            progress(name)
        SlowScene.release.wait(5)
        progress("cameras")
        self.db = ObjectDB(":memory:")
        self.detector = NS(device="cpu")
        self.depth = NS(model=NS(path="models/crestereo/x.onnx", session=NS(get_providers=lambda: ["CPUExecutionProvider"])))
        self.rerun, self.last_log = False, None


class BrokenScene:
    def __init__(self, cfg, *, backend=None, live=True, progress=None):
        progress("arm")
        raise ConnectionError("arm API not running")


@pytest.fixture
def times_file(tmp_path, monkeypatch):
    import robot_pick.app.models as models

    monkeypatch.setattr(models, "TIMES_FILE", tmp_path / "times.json")
    return tmp_path / "times.json"


def test_load_progress_runs_through_the_stages_and_remembers_their_times(tools, times_file, monkeypatch):
    import robot_pick.app.scene as scene

    SlowScene.release = threading.Event()
    monkeypatch.setattr(scene, "Scene", SlowScene)
    assert tools.loading.snapshot()["state"] == "idle"
    first = tools.load_models()
    time.sleep(0.1)
    p = tools.loading.snapshot()
    assert first["state"] == "loading" and p["stage"] == "detector" and 0 < p["progress"] < 1
    assert [s["state"] for s in p["stages"][:4]] == ["done", "done", "done", "running"]
    assert p["estimate_from"] == "defaults" and p["remaining_s"] > 0
    assert tools.load_models()["state"] == "loading"  # a second call does not start a second load
    SlowScene.release.set()
    assert isinstance(tools.scene, SlowScene)  # waits for the load
    p = tools.loading.snapshot()
    assert p["state"] == "ready" and p["percent"] == 100 and all(s["state"] == "done" for s in p["stages"])
    assert set(json.loads(times_file.read_text())[CFG["detect"]["backend"]]) >= {"detector", "cameras"}
    other = RobotTools(CFG, db=ObjectDB(":memory:"), live=False)
    other.loading.start(CFG["detect"]["backend"])
    assert other.loading.snapshot()["estimate_from"] == "last load"


def test_failed_load_reports_the_error_and_the_next_call_retries(tools, times_file, monkeypatch):
    import robot_pick.app.scene as scene

    monkeypatch.setattr(scene, "Scene", BrokenScene)
    r = tools.call("refresh_view", {"look_for": []})
    assert not r["ok"] and "arm API not running" in r["error"]
    p = tools.loading.snapshot()
    assert p["state"] == "error" and "arm API not running" in p["error"] and p["stages"][0]["state"] == "failed"
    SlowScene.release = threading.Event()
    SlowScene.release.set()
    monkeypatch.setattr(scene, "Scene", SlowScene)
    tools.load_models(wait=True)
    assert tools.loading.snapshot()["state"] == "ready"


def _serve_api(tools):
    from robot_pick.app.api import make_server

    httpd = make_server(tools, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _get(base, path):
    return json.load(urllib.request.urlopen(f"{base}{path}"))


def test_model_endpoints(tools, times_file, monkeypatch):
    import robot_pick.app.scene as scene

    SlowScene.release = threading.Event()
    monkeypatch.setattr(scene, "Scene", SlowScene)
    httpd, base = _serve_api(tools)
    try:
        m = _get(base, "/model")
        backend = CFG["detect"]["backend"]
        assert m["state"] == "idle" and m["detector"]["backend"] == backend and not m["detector"]["loaded"]
        assert m["depth"]["model"] == CFG["depth"]["model"] and m["agent"]["model"] and not m["agent"]["started"]
        req = urllib.request.Request(f"{base}/model/load", data=b"", method="POST")
        assert json.load(urllib.request.urlopen(req))["state"] == "loading"
        time.sleep(0.1)
        p = _get(base, "/model/progress")
        assert p["state"] == "loading" and p["stage"] == "detector" and len(p["stages"]) == 7
        assert _get(base, "/status")["models"] == "loading"
        SlowScene.release.set()
        tools._load_thread.join(5)
        m = _get(base, "/model")
        assert m["state"] == "ready" and m["detector"]["loaded"] and m["detector"]["device"] == "cpu"
        assert m["depth"]["loaded"] and m["depth"]["file"].endswith(".onnx")
        assert m["depth"]["providers"] == ["CPUExecutionProvider"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_motion_path_and_work_area_endpoints(tools):
    from pathlib import Path

    from robot_pick.arm.driver import down
    from robot_pick.arm.safety import SafeArm
    from robot_pick.arm.work_area import WorkArea
    from robot_pick.kin.urdf_model import RobotModel
    from test_safety import FakeArm

    tools.work_area = WorkArea(0.4, (0.0, 0.0, 0.0), "station.yaml")
    httpd, base = _serve_api(tools)
    try:
        r = _get(base, "/motion/path")
        assert r["current"] is None and r["recent"] == [] and r["frame"] == "BASE"
        assert r["work_area"]["radius_m"] == 0.4
        model = RobotModel.from_file(Path(__file__).with_name("elrobot_model.urdf"))
        tools._safe = SafeArm(FakeArm(), model, CFG, out=lambda *_: None, work_area=tools.work_area)
        tools._safe.move_to(down(0.16, 0, 0.06), label="first")
        tools._safe.move_to(down(0.16, 0.02, 0.06), label="second")
        r = _get(base, "/motion/path")
        assert r["current"]["label"] == "second" and r["current"]["status"] == "reached"
        assert [p["label"] for p in r["recent"]] == ["first"] and len(r["current"]["tcp_path_m"]) == 25
        wa = _get(base, "/work-area")["work_area"]
        assert wa == {"shape": "sphere", "radius_m": 0.4, "center_m": [0.0, 0.0, 0.0], "frame": "BASE",
                      "units": "m", "source": "station.yaml"}
        tools.work_area = None
        r = _get(base, "/work-area")
        assert r["work_area"] is None and "workspace box" in r["note"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_rerun_drawing_of_work_area_and_paths():
    import rerun as rr

    from robot_pick.app import viz
    from robot_pick.arm.work_area import WorkArea

    rr.init("robot_pick_test")
    rr.memory_recording()
    strips = viz.work_area_lines((0.0, 0.0, 0.0), 0.4)
    pts = np.vstack(strips)
    assert np.allclose(np.linalg.norm(pts, axis=1), 0.4) and pts[:, 2].min() >= -1e-9  # on the sphere, above the table
    viz.log_work_area(WorkArea(0.4, (0.0, 0.0, 0.0), "t"))
    viz.log_work_area(None)
    path = {"id": 2, "label": "hover", "status": "moving", "tcp_path_m": [[0.1, 0, 0.1], [0.12, 0, 0.08]],
            "target": {"position_m": [0.12, 0, 0.08]}}
    viz.log_motion(path, [{**path, "id": 1, "status": "reached"}, path])
    viz.log_motion(None)


def test_pictures_are_this_runs_only(tools, tmp_path):
    """Before this run's first look: 404, never an earlier run's picture (it looked current)."""
    httpd, base = _serve_api(tools)
    try:
        for path in ("/frame.jpg", "/depth.jpg", "/anaglyph.jpg"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + path)
            assert e.value.code == 404 and "this run" in json.load(e.value)["error"]
        f = tmp_path / "frame.jpg"
        f.write_bytes(b"\xff\xd8 this run")
        tools.last_frame = str(f)
        assert urllib.request.urlopen(base + "/frame.jpg").read() == b"\xff\xd8 this run"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_uncalibrated_arm_error_names_the_motor(monkeypatch):
    from robot_pick.arm.driver import _Http

    h = _Http("http://x/api/v1", "A1")
    monkeypatch.setattr(h, "call", lambda *a, **k: [{"id": "A1", "calibrated": False, "uncalibrated_motors": [7]}])
    with pytest.raises(RuntimeError, match=r"motor\(s\) 7 have no saved range"):
        h.state()


# -- robot profiles ------------------------------------------------------------------------------

def test_robot_profiles_have_their_own_arm_calibration_and_memory(tmp_path):
    import robot_pick
    from robot_pick import ROOT, apply_robot, calib_path, detect_robot, load_config, robot_data_path

    a, b = load_config(robot="elrobot-12v"), load_config(robot="elrobot-7v4")
    assert a["arm_api"]["arm_id"] == "5B8E113005" and b["arm_api"]["arm_id"] == "5B61037142"
    assert a["safety"]["min_supply_v"] == 10 and b["safety"]["min_supply_v"] == 5.5
    assert a["safety"]["speed_fraction"] == b["safety"]["speed_fraction"]  # shared unless a profile overrides it
    assert calib_path("stereo.npz") == ROOT / "calib" / "elrobot-7v4" / "stereo.npz"  # the last one applied
    assert robot_data_path("objects.db") == ROOT / "data" / "elrobot-7v4" / "objects.db"
    apply_robot(a, "elrobot-12v")
    assert calib_path("hand_eye.npz").parent.name == "elrobot-12v"
    with pytest.raises(ValueError):
        load_config(robot="nope")
    # auto: the profile whose arm the station sees; none or no answer: the first one
    assert detect_robot(a, [{"id": "5B61037142"}])[0] == "elrobot-7v4"
    assert detect_robot(a, [{"id": "5B8E113005"}, {"id": "X"}])[0] == "elrobot-12v"
    assert detect_robot(a, [])[0] == "elrobot-12v"
    import unittest.mock as um

    with um.patch.object(robot_pick, "connected_arms", lambda cfg, timeout=2.0: None):  # arm API down
        name, why = detect_robot(a)
        assert name == "elrobot-12v" and "not answering" in why
    assert "all connected" in detect_robot(a, [{"id": "5B8E113005"}, {"id": "5B61037142"}])[1]
    robot_pick.apply_robot(load_config(), CFG["robot"])  # back to the suite's profile


def test_switching_robots_over_the_api(tools, monkeypatch):
    import robot_pick

    monkeypatch.setattr(robot_pick, "connected_arms", lambda cfg, timeout=2.0: [
        {"id": "5B61037142", "calibrated": False, "uncalibrated_motors": [7]}])
    httpd, base = _serve_api(tools)
    httpd.preload = False

    def post(name):
        req = urllib.request.Request(f"{base}/robot", data=json.dumps({"name": name}).encode(), method="POST")
        try:
            return json.load(urllib.request.urlopen(req))
        except urllib.error.HTTPError as e:
            return {"status": e.code, **json.load(e)}
    try:
        r = _get(base, "/robots")
        rows = {x["name"]: x for x in r["robots"]}
        assert rows["elrobot-7v4"]["connected"] and rows["elrobot-7v4"]["uncalibrated_motors"] == [7]
        assert not rows["elrobot-12v"]["connected"] and set(rows["elrobot-12v"]["calibration"]) == {"stereo", "hand_eye", "self_mask"}
        tools.last_frame = "old.jpg"
        r = post("elrobot-7v4")
        assert r["ok"] and r["arm_id"] == "5B61037142" and tools.cfg["robot"] == "elrobot-7v4"
        assert tools.last_frame is None and _get(base, "/status")["robot"] == "elrobot-7v4"
        assert _get(base, "/robots")["active"] == "elrobot-7v4"
        assert post("nope")["status"] == 409
        tools.held = {"label": "ball"}
        assert "put it down" in post("elrobot-12v")["error"] and tools.cfg["robot"] == "elrobot-7v4"
        tools.held = None
        assert post("elrobot-12v")["ok"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        robot_pick.apply_robot(robot_pick.load_config(), CFG["robot"])


def test_a_look_needs_no_arm_and_no_hand_eye_calibration(tmp_path, monkeypatch):
    """Pictures, depth and 2D detections come from the cameras alone: with the arm API away and no
    camera-on-gripper calibration a look still gives them, only without object positions."""
    import robot_pick.app.scene as scene
    from robot_pick.perception.detect import Box2D

    monkeypatch.setattr(scene, "ROOT", tmp_path)
    img = np.full((240, 320, 3), 128, np.uint8)

    class NoArm:
        def state(self):
            raise RuntimeError("arm 5B61037142 not on the station: []")

    s = scene.Scene.__new__(scene.Scene)
    s.cfg, s.arm, s.T_tool_cam = CFG, NoArm(), None
    s.cam = NS(read=lambda: (img, img, 0.0))
    s.depth = NS(compute=lambda a, b: (img, np.full((240, 320), 0.3, np.float32), np.eye(3)), last_right=img,
                 rect=NS(baseline_m=0.07))
    s.detector = NS(detect=lambda image, prompts: [Box2D("ball", 0.9, (10, 10, 60, 60))])
    s.db, s.self_mask, s.mask_gripper, s.server, s.rerun, s.last_log = ObjectDB(":memory:"), None, None, None, False, None
    r = s.observe(["ball"], settle_s=0)
    assert r["objects"] == [] and r["footprint"] is None and "camera-on-gripper" in r["no_pose"]
    assert any(d.label == "ball" for _, d, _ in r["detections"])
    assert r["depth_image"].is_file() and r["frame"].is_file() and r["anaglyph_image"].is_file()
    s.T_tool_cam = np.eye(4)  # calibrated, but the arm API is away: the reason says so
    assert "arm pose unavailable" in s.observe(["ball"], settle_s=0)["no_pose"]


def test_look_tool_never_moves_the_arm(tools, monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "_look", lambda prompts: calls.append(prompts) or {
        "objects": [], "detections": [], "no_pose": "no camera-on-gripper calibration", "frame": "f.jpg"})
    monkeypatch.setattr("robot_pick.app.scene.go_view", lambda cfg, safe: pytest.fail("look must not move the arm"))
    r = tools.call("look", {"look_for": ["red ball"]})
    assert r["ok"] and r["moved_to_view"] is False and r["positions"] is False and calls
    assert "camera-on-gripper" in r["no_positions_because"]
