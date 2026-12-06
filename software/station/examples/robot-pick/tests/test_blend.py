"""Blended motion (app/blend.py, SafeArm.run_blended): offline, no arm API."""
import copy
import math
import time

import numpy as np
import pytest
from offline_twin import LOOK, URDF, OfflineTwin, twin_safe

from robot_pick import load_config
from robot_pick.app import blend, scene
from robot_pick.arm.driver import ArmState, down
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.urdf_model import RobotModel

CFG = load_config()


def cfg_blend(on=True, **motion):
    c = copy.deepcopy(CFG)
    c["motion"] = {"blend": on, **motion}
    return c


@pytest.fixture()
def twin():
    real = twin_safe(CFG, LOOK)
    sim = twin_safe(CFG, LOOK, real.model)
    scene._SIM.clear()
    scene._SIM.update(safe=sim, pts={}, cam=None)  # the planner's twin: offline (no arm API)
    yield real, sim
    scene._SIM.clear()


def legs():
    above, hover = down(0.15, 0.02, 0.075, -1.47), down(0.15, 0.02, 0.045, -1.47)
    return [lambda a: a.move_to(above, label="above it"), (lambda a: a.move_to(hover, label="hover"), 0.1)]


def test_blending_off_runs_each_move_on_the_arm(twin):
    real, _ = twin
    r = blend.run(cfg_blend(False), real, "above, hover", legs())
    assert r["ok"] and r["status"] == "reached"
    assert [p["label"] for p in real.paths] == ["above it", "hover"]  # two separate moves, as before


def test_blending_on_plans_in_the_twin_and_runs_one_motion(twin):
    real, _ = twin
    speeds = []
    send = real.arm.send_goals
    real.arm.send_goals = lambda q, speed, accel=10, wait=False, **kw: speeds.append(speed) or send(q, speed, accel, wait, **kw)
    r = blend.run(cfg_blend(True, transit_speed_fraction=0.5), real, "above, hover", legs())
    assert r["ok"] and r["status"] == "reached", r
    assert speeds == [750, 150]  # transit at motion.transit_speed_fraction; the hover keeps its own (descent) fraction
    # the arm checked both segments itself and ended where the twin's last move ended
    assert [p["label"] for p in real.paths] == ["above, hover: above it", "above, hover: hover"]
    assert np.allclose(real.model.tcp(real.arm.q)[:3, 3], [0.15, 0.02, 0.045], atol=1e-3)
    assert real._motion_goal is not None and np.allclose(real._motion_goal[:7], real.arm.q[:7])


def test_blending_refuses_before_moving_when_a_segment_fails_the_check(twin):
    real, _ = twin
    q0 = real.arm.q.copy()
    bad = np.array(q0[:7])
    bad[5] = math.radians(110)  # joint 6 beyond its limit margin
    r = real.run_blended([q0[:7], bad], label="t")
    assert not r["ok"] and r["status"] == "blocked"
    assert np.allclose(real.arm.q, q0)


class FakeServoArm:
    """A 'real' arm for the sending loop: joints move toward the last goal at `rate` rad/s (sag: stop `sag` short)."""

    simulated = False

    def __init__(self, model, q0, rate=1.0, sag=0.0, refuse_at=None, stuck=False):
        self.model, self.q = model, np.array(q0, float)
        self.goal, self.rate, self.sag, self.stuck = self.q[:7].copy(), rate, sag, stuck
        self.t = time.monotonic()
        self.sent, self.holds, self.refuse_at = [], 0, refuse_at
        self.tickets, self.held_ticket, self.bad_voltage_polls, self.grippers = [], None, 0, []

    def _advance(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        if self.stuck:
            return
        d = self.goal - self.q[:7]
        n = float(np.abs(d).max())
        target = self.goal - np.sign(d) * min(self.sag, n)
        dd = target - self.q[:7]
        m = float(np.abs(dd).max())
        if m > 1e-9:
            self.q[:7] += dd * min(1.0, self.rate * dt / m)

    def state(self):
        self._advance()
        v = 12.2
        if self.bad_voltage_polls:  # isolated outliers, like the far servos report
            self.bad_voltage_polls -= 1
            v = 9.0
        return ArmState(self.q.copy(), self.model.tcp(self.q), 0.5, True, True, time.time(),
                        [{"motor": i, "torque_enabled": True, "voltage_v": v if i == 7 else 12.2, "error": None}
                         for i in range(1, 9)])

    def send_goals(self, q7, speed, accel=10, wait=False, after_ticket=None, gripper=None):
        self._advance()
        self.grippers.append(gripper)
        self.tickets.append(after_ticket)
        if self.held_ticket is not None and after_ticket is not None and after_ticket < self.held_ticket:
            self.sent.append((np.asarray(q7, float)[:7].copy(), wait, None))
            return {"motion": {"status": "refused"}, "detail": "superseded: a HOLD came in between"}
        k = len(self.sent)
        progress = None
        if self.sent:
            prev, now = np.asarray(self.sent[-1][0]), self.q[:7]
            start = np.asarray(self.sent[-2][0]) if len(self.sent) > 1 else self.start
            d = prev - start
            j = int(np.argmax(np.abs(d)))
            progress = float((now[j] - start[j]) / d[j]) if abs(d[j]) > 1e-9 else 1.0
        self.sent.append((np.asarray(q7, float)[:7].copy(), wait, progress))
        if self.refuse_at == k:
            return {"motion": {"status": "refused"}, "detail": "collision: test"}
        self.goal = np.asarray(q7, float)[:7].copy()
        if not wait:
            return {"motion": {"status": "sent"}, "duration_s": 0.2, "ticket": 100 + k}
        while float(np.abs(self.goal - self.q[:7]).max()) > self.sag + 1e-6:
            time.sleep(0.01)
            self._advance()
        return {"motion": {"status": "reached", "duration_ms": 10}}

    def hold(self):
        self.holds += 1
        self.goal = self.q[:7].copy()
        return {"held": True}


def real_safe(arm, model):
    s = SafeArm(arm, model, CFG, real=True, auto=True, out=lambda *_: None, work_area=None)
    s.tool_clearance = None  # speed: the loop is under test, not the clearance check
    s.driven = True
    return s


def waypoints(model):
    q = np.array(LOOK, float)
    out = []
    for k in range(1, 4):
        w = q[:7].copy()
        w[0] += math.radians(10) * k  # base turns 10 deg per waypoint
        out.append(w)
    return out


def test_sending_loop_blends_each_goal_in_before_the_last_is_reached():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, rate=math.radians(60))
    arm.start = np.array(LOOK, float)[:7]
    s = real_safe(arm, model)
    r = s.run_blended(waypoints(model), label="t", speed=450)
    assert r["ok"] and r["status"] == "reached", r
    assert [w for _, w, _ in arm.sent] == [False, False, True]  # only the last goal waits
    for _, _, prog in arm.sent[1:]:  # each next goal went out at ~85 % of the previous segment, not after arrival
        assert 0.8 <= prog < 1.0
    assert arm.holds == 0


def test_sending_loop_tolerates_sag_short_of_the_blend_point():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, rate=math.radians(60), sag=math.radians(2))  # 2 deg of a 10 deg segment: 80 %
    arm.start = np.array(LOOK, float)[:7]
    s = real_safe(arm, model)
    r = s.run_blended(waypoints(model), label="t", speed=450)
    assert r["ok"], r
    assert arm.holds == 0


def test_sending_loop_holds_on_a_refused_goal_and_sends_nothing_more():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, rate=math.radians(60), refuse_at=1)
    arm.start = np.array(LOOK, float)[:7]
    s = real_safe(arm, model)
    r = s.run_blended(waypoints(model), label="t", speed=450)
    assert not r["ok"] and r["status"] == "refused"
    assert arm.holds == 1 and len(arm.sent) == 2


def test_sending_loop_holds_when_the_arm_stops_making_progress():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, stuck=True)
    arm.start = np.array(LOOK, float)[:7]
    s = real_safe(arm, model)
    t0 = time.monotonic()
    r = s.run_blended(waypoints(model), label="t", speed=450)
    assert not r["ok"] and r["status"] == "stalled" and arm.holds == 1 and len(arm.sent) == 1
    assert time.monotonic() - t0 < 2.0


def test_sending_loop_passes_the_ticket_so_an_external_hold_ends_the_blend():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, rate=math.radians(60))
    arm.start = np.array(LOOK, float)[:7]
    s = real_safe(arm, model)
    r = s.run_blended(waypoints(model), label="t", speed=450)
    assert r["ok"] and arm.tickets == [None, 100, 101]  # each goal names the previous one's ticket
    arm2 = FakeServoArm(model, LOOK, rate=math.radians(60))
    arm2.start = np.array(LOOK, float)[:7]
    arm2.held_ticket = 101  # a watchdog HOLD arrived after the first goal: the API refuses the second
    s2 = real_safe(arm2, model)
    r2 = s2.run_blended(waypoints(model), label="t", speed=450)
    assert not r2["ok"] and r2["status"] == "refused" and len(arm2.sent) == 2


def test_sending_loop_ignores_isolated_bad_polls_but_holds_on_three():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, rate=math.radians(60))
    arm.start = np.array(LOOK, float)[:7]
    arm.bad_voltage_polls = 2  # two outliers in a row: not a fault
    s = real_safe(arm, model)
    s.health = lambda: []  # (the before/after checks are SafeArm's own; the loop's debounce is under test)
    assert s.run_blended(waypoints(model), label="t", speed=450)["ok"]
    arm2 = FakeServoArm(model, LOOK, rate=math.radians(60))
    arm2.start = np.array(LOOK, float)[:7]
    arm2.bad_voltage_polls = 1000  # the supply really sags
    s2 = real_safe(arm2, model)
    s2.health = lambda: []  # (the before/after checks are SafeArm's own; the loop's debounce is under test)
    r = s2.run_blended(waypoints(model), label="t", speed=450)
    assert not r["ok"] and r["status"] == "motor_fault" and arm2.holds == 1


def test_sending_loop_holds_when_the_api_goes_away():
    model = RobotModel.from_file(URDF)
    arm = FakeServoArm(model, LOOK, rate=math.radians(60))
    arm.start = np.array(LOOK, float)[:7]
    calls = {"n": 0}
    real_state = arm.state

    def flaky():
        calls["n"] += 1
        if calls["n"] > 3:
            raise ConnectionError("arm API down")
        return real_state()

    arm.state = flaky
    s = real_safe(arm, model)
    s.health = lambda: []
    r = s.run_blended(waypoints(model), label="t", speed=450)
    assert not r["ok"] and r["status"] == "error" and arm.holds == 1


def test_jaws_open_on_the_way_down_only_where_the_move_asks_for_it(twin):
    """Operator: the jaws open during the move down to hover, as one movement; elsewhere the gripper is not written
    (a squeeze on a held object must survive the carry)."""
    real, _ = twin
    sent = []
    send = real.arm.send_goals
    real.arm.send_goals = lambda q, speed, accel=10, wait=False, **kw: sent.append(kw.get("gripper")) or send(q, speed, accel, wait, **kw)
    real.arm.q[7] = 2.2026  # jaws closed
    above, hover = down(0.15, 0.02, 0.075, -1.47), down(0.15, 0.02, 0.045, -1.47)
    r = blend.run(cfg_blend(True), real, "turn, hover", [lambda a: a.move_to(above, label="above it"),
                                                       lambda a: a.move_to(hover, gripper=0.8, label="hover, jaws opening")])
    assert r["ok"], r
    assert sent == [None, 0.8]
    assert real.arm.state().gripper == pytest.approx(0.8)


def test_motion_sync_false_asks_for_equal_joint_speeds(twin):
    real, _ = twin
    kws = []
    send = real.arm.send_goals
    real.arm.send_goals = lambda q, speed, accel=10, wait=False, **kw: kws.append(kw) or send(q, speed, accel, wait, **kw)
    assert blend.run(cfg_blend(True, sync=False), real, "above, hover", legs())["ok"]
    assert [k.get("sync") for k in kws] == [False, False]
    kws.clear()
    real.arm.q[:] = LOOK
    assert blend.run(cfg_blend(True), real, "above, hover", legs())["ok"]
    assert [k.get("sync", True) for k in kws] == [True, True]
