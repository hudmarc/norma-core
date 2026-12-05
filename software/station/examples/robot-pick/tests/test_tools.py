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
    assert o["status"] == "present" and o["reachable"] and o["colour"] == "red"
    assert "within reach" in o["position_hint"] and "left" in o["position_hint"]
    assert len(tools.call("find_objects", {"query": ""})["objects"]) == 3
    assert position_hint(0.25, 0.0, (0.09, 0.155)).endswith("too far to reach")


def test_plan_grasp_feasible_and_not(tools):
    ids = {o["label"]: o["id"] for o in tools.call("find_objects", {"query": ""})["objects"]}
    ok = tools.call("plan_grasp", {"object_id": ids["ball"]})
    assert ok["feasible"] and ok["plan_id"] in tools.plans
    far = tools.call("plan_grasp", {"object_id": ids["cube"]})
    assert not far["feasible"] and far["plan_id"] is None and "too far" in far["reason"]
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
        self.answers, self.moves = list(answers), []

    def move_to(self, T, gripper=None, *, label=""):
        self.moves.append(label)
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
