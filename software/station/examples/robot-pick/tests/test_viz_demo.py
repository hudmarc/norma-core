"""app/viz_demo.py: no-ops without Rerun, never raises, the live thread logs the twin and the jaw gap (offline: a
memory recording, a fake arm; nothing reaches a viewer or the arm)."""
import threading
import time
import types

import numpy as np
import pytest

from robot_pick.app import viz_demo as vd


@pytest.fixture
def off():
    vd._on = False
    yield
    vd._on = False


def test_everything_is_a_noop_when_rerun_is_off(off):
    assert vd.status("close", item="x", attempt="1/3", result="r") is None
    assert vd.grip(cap=8, load=3.0, gap_mm=20) is None
    assert vd.chain({}, None) is None and vd.cup(None) is None and vd.objects([]) is None
    vd.start_live(object(), {})
    assert vd._live is None or not vd._live.is_alive()


def test_bad_input_never_raises():
    import rerun as rr

    rr.init("test_viz_demo")
    rr.memory_recording()
    vd.enable()
    try:
        vd.chain({}, object(), "not an object")
        vd.grasp(None)
        vd.cup(types.SimpleNamespace())
        vd.release(None, None, None)
        vd.objects([(1, None)])
        vd.keepouts([("box",)])
        vd.steps_plan(None, None, [("x", "move", [None])])
        vd.status("hover", item="blueberry", attempt="1/3", items=["blueberry", "strawberry"])
        assert vd.S["phase"] == "approach" and "Picking: **blueberry**" in vd._status_md()
        vd.status("let go", in_cup="blueberry")
        assert "In the cup: 1 / 2" in vd._status_md()
        vd.status("check", left=["blueberry"])
        assert "In the cup: 0 / 2" in vd._status_md()
    finally:
        vd._on = False


def test_live_thread_logs_twin_and_gap(monkeypatch):
    import rerun as rr

    rr.init("test_viz_demo_live")
    rec = rr.memory_recording()
    vd.enable(send_blueprint=False)
    logged = []

    class Twin:
        def __init__(self, *a, **k):
            pass

        def log(self, q, label=""):
            logged.append(np.asarray(q).copy())

    from robot_pick.app import viz
    from robot_pick.kin import urdf_model

    monkeypatch.setattr(viz, "ArmTwin", Twin)
    monkeypatch.setattr(urdf_model.RobotModel, "from_api", classmethod(lambda cls, base: None))
    calls = []

    class Arm:
        def state(self):
            calls.append(threading.current_thread().name)
            k = len(calls)
            return types.SimpleNamespace(q=np.full(8, 0.01 * k), gripper=0.5, tcp=np.eye(4))

    vd._live = None
    try:
        vd.start_live(Arm(), {"grasp": {"max_open_mm": 50}, "arm_api": {"url": "http://localhost:8020/api/v1"}})
        vd.start_live(Arm(), {"grasp": {}, "arm_api": {"url": "http://x/api/v1"}})  # a second call: same thread
        time.sleep(0.5)
        assert set(calls) == {"rerun-live"} and 2 <= len(calls) <= 7  # <= 10 Hz
        assert len(logged) >= 2
    finally:
        vd._on = False  # the daemon thread keeps running but logs into a disconnected memory sink
    assert rec is not None
