"""SafeArm rules on a fake arm: no API, no hardware."""
import math
from pathlib import Path

import numpy as np
import pytest

from robot_pick import load_config
from robot_pick.arm.driver import Plan, down
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.urdf_model import RobotModel

MODEL = RobotModel.from_file(Path(__file__).with_name("elrobot_model.urdf"))
CFG = load_config()
Q_READY = np.zeros(8)  # zero pose: arm stretched forward, level, tool ~22 cm above the table


class FakeArm:
    simulated = True

    def __init__(self, q_goal=None, ok=True, reason=""):
        self.q = Q_READY.copy()
        self.q_goal, self.ok, self.reason = q_goal, ok, reason
        self.executed = []

    def plan(self, T, gripper=None):
        g = self.q.copy() if self.q_goal is None else np.asarray(self.q_goal, float)
        return Plan(T, self.q.copy(), g, gripper, self.ok, self.reason, {})

    def execute(self, plan, speed, accel=10):
        self.executed.append((plan, speed))
        self.q = plan.q_goal.copy()
        return {"status": "reached"}

    def set_gripper(self, open_, speed=300):
        return {"status": "reached"}

    def hold(self):
        return {"held": True}

    def set_torque(self, enabled):
        return {}

    def state(self):  # healthy servos (FakeRealArm can trip one)
        from types import SimpleNamespace

        return SimpleNamespace(motors=[{"motor": i, "torque_enabled": True, "voltage_v": 12.0, "error": None}
                                       for i in range(1, 9)])


def safe(arm, **kw):
    return SafeArm(arm, MODEL, CFG, out=lambda *_: None, **kw)


def test_fk_tcp_is_above_table_for_test_pose():
    assert MODEL.tcp(Q_READY)[2, 3] > 0.05


def test_ok_move_executes_at_capped_speed():
    arm = FakeArm(q_goal=Q_READY + np.radians([10, 0, 0, 0, 0, 0, 0, 0]))
    r = safe(arm).move_to(down(0.16, 0, 0.06))
    assert r["ok"] and arm.executed[0][1] == 300
    assert abs(r["check"].max_delta_deg - 10) < 1e-6 and r["check"].max_delta_joint == 1


@pytest.mark.parametrize("xyz", [(0.40, 0, 0.06), (0.16, 0.30, 0.06), (0.16, 0, 0.0), (0.16, 0, 0.5)])
def test_target_outside_workspace_box_is_blocked(xyz):
    arm = FakeArm()
    r = safe(arm).move_to(down(*xyz))
    assert not r["ok"] and r["status"] == "blocked" and "workspace box" in r["problems"][0]
    assert arm.executed == []


def test_joint_within_margin_of_limit_is_blocked():
    q = Q_READY.copy()
    q[0] = math.radians(86.0)  # limit 88.9, margin 5
    arm = FakeArm(q_goal=q)
    r = safe(arm).move_to(down(0.16, 0, 0.06))
    assert not r["ok"] and any("joint 1" in p for p in r["problems"])


def test_api_refusal_is_blocked():
    r = safe(FakeArm(ok=False, reason="unreachable: too far")).move_to(down(0.16, 0, 0.06))
    assert not r["ok"] and "unreachable" in r["problems"][-1]


def test_large_single_move_is_blocked():
    q = Q_READY.copy()
    q[4] = math.radians(150)
    r = safe(FakeArm(q_goal=q)).move_to(down(0.16, 0, 0.06))
    assert not r["ok"] and any("intermediate pose" in p for p in r["problems"])


def test_path_through_the_table_is_blocked():
    q = Q_READY.copy()
    q[1], q[2] = math.radians(30), math.radians(60)  # shoulder and elbow bent down: tool ~15 cm below the table
    assert MODEL.tcp(q)[2, 3] < 0
    r = safe(FakeArm(q_goal=q)).move_to(down(0.16, 0, 0.06))
    assert not r["ok"] and any("above the table" in p for p in r["problems"])


def test_real_arm_needs_flag_and_confirmation():
    class Real(FakeArm):
        simulated = False

    with pytest.raises(ValueError):
        SafeArm(Real(), MODEL, CFG)
    arm = Real(q_goal=Q_READY + np.radians([5, 0, 0, 0, 0, 0, 0, 0]))
    r = SafeArm(arm, MODEL, CFG, real=True, confirm=lambda _: "no", out=lambda *_: None).move_to(down(0.16, 0, 0.06))
    assert r["status"] == "cancelled" and arm.executed == []


class FakeRealArm(FakeArm):
    """A 'real' arm whose servos can trip a protection: after `trip_after` executed moves, motor 3
    reports overload and no torque (what an ST3215 does when it cuts its output)."""

    simulated = False

    def __init__(self, trip_after=None, **kw):
        super().__init__(**kw)
        self.trip_after = trip_after

    def state(self):
        from types import SimpleNamespace

        tripped = self.trip_after is not None and len(self.executed) >= self.trip_after
        motors = [{"motor": i, "torque_enabled": not (tripped and i == 3), "voltage_v": 12.1,
                   "error": "status register: overload" if tripped and i == 3 else None} for i in range(1, 9)]
        return SimpleNamespace(motors=motors)


def real_safe(arm):
    return SafeArm(arm, MODEL, CFG, real=True, auto=True, out=lambda *_: None)


def test_a_servo_that_trips_during_a_move_stops_everything_after_it():
    """The arm went limp mid-pick: the next steps must not be sent to a half-powered arm."""
    arm = FakeRealArm(trip_after=1, q_goal=Q_READY + np.radians([5, 0, 0, 0, 0, 0, 0, 0]))
    s = real_safe(arm)
    r = s.move_to(down(0.16, 0, 0.06))
    assert not r["ok"] and r["status"] == "motor_fault"
    assert any("motor 3" in p and "overload" in p for p in r["problems"])
    assert any("torque switched OFF" in p for p in r["problems"])
    again = s.move_to(down(0.16, 0, 0.06))
    assert again["status"] == "motor_fault" and len(arm.executed) == 1  # refused before moving
    assert s.gripper(0.0)["status"] == "motor_fault"


def test_torque_off_before_the_first_move_is_not_a_fault():
    """A relaxed arm at startup has no torque; the first move switches it on."""
    from types import SimpleNamespace

    from robot_pick.arm.driver import health_problems

    relaxed = SimpleNamespace(motors=[{"motor": i, "torque_enabled": False, "voltage_v": 12.0, "error": None}
                                      for i in range(1, 9)])
    assert health_problems(relaxed, expect_torque=False) == []
    assert len(health_problems(relaxed, expect_torque=True)) == 8
    sagging = SimpleNamespace(motors=[{"motor": 1, "torque_enabled": True, "voltage_v": 8.4, "error": None}])
    assert "supply 8.4 V" in health_problems(sagging, expect_torque=True)[0]


def test_stop_holds_the_arm_and_refuses_every_move_until_cleared():
    arm = FakeArm(q_goal=Q_READY + np.radians([5, 0, 0, 0, 0, 0, 0, 0]))
    s = safe(arm)
    assert s.stop() == {"ok": True, "held": {"held": True}}
    assert s.move_to(down(0.16, 0, 0.06))["status"] == "stopped"  # a pick's recovery lift included
    assert s.gripper(1.0)["status"] == "stopped"
    assert arm.executed == []
    s.stopped = False  # the next operator request
    assert s.move_to(down(0.16, 0, 0.06))["ok"]


# -- work-area sphere (station.yaml) and recorded paths ------------------------------------------

from robot_pick.arm.work_area import WorkArea, load_work_area  # noqa: E402


def _q(j, deg):
    q = Q_READY.copy()
    q[j] = math.radians(deg)
    return q


def test_target_outside_work_area_sphere_is_blocked():
    arm = FakeArm()
    r = safe(arm, work_area=WorkArea(0.20, (0.0, 0.0, 0.0), "t")).move_to(down(0.25, 0, 0.06))  # 25.7 cm out
    assert not r["ok"] and r["status"] == "blocked" and "work-area" in " ".join(r["problems"])
    assert arm.executed == []


def test_path_leaving_the_work_area_is_blocked_but_coming_back_in_is_not():
    # zero pose: tool 38.9 cm from the base origin; joint 3 at -20 deg swings it out to 43.6 cm
    out = FakeArm(q_goal=_q(2, -20))
    r = safe(out, work_area=WorkArea(0.40, (0.0, 0.0, 0.0), "t")).move_to(down(0.16, 0, 0.06))
    assert not r["ok"] and any("on the way" in p for p in r["problems"])
    back = FakeArm(q_goal=_q(2, 20))  # 33.2 cm: starts outside a 35 cm sphere, ends inside
    assert safe(back, work_area=WorkArea(0.35, (0.0, 0.0, 0.0), "t")).move_to(down(0.16, 0, 0.06))["ok"]


def test_no_work_area_means_only_the_box():
    arm = FakeArm(q_goal=_q(2, -20))
    assert safe(arm, work_area=None).move_to(down(0.16, 0, 0.06))["ok"]


def test_every_checked_move_is_recorded_as_a_path_with_its_status():
    seen = []
    s = safe(FakeArm(q_goal=_q(0, 10)), work_area=WorkArea(0.45, (0.0, 0.0, 0.0), "t"))
    s.on_path = lambda p: seen.append(p["status"])
    assert s.move_to(down(0.16, 0, 0.06), label="hover")["ok"]
    p = s.current_path()
    assert seen == ["planned", "moving", "reached"] and p["label"] == "hover" and p["ok"]
    assert len(p["tcp_path_m"]) == len(p["waypoints"]) == 25 and p["waypoints"][-1]["s"] == 1.0
    assert np.allclose(p["tcp_path_m"][0], MODEL.tcp(Q_READY)[:3, 3], atol=1e-4)
    assert np.allclose(p["goal"]["joints_rad"], _q(0, 10), atol=1e-4)
    assert p["max_work_area_m"] is not None and p["target"]["position_m"] == [0.16, 0.0, 0.06]
    s.move_to(down(0.5, 0, 0.06), label="too far")
    assert s.current_path()["status"] == "blocked" and len(s.paths) == 2 and s.paths[0]["id"] == 1


def test_stopped_moves_are_not_recorded():
    s = safe(FakeArm(), work_area=None)
    s.stopped = True
    assert s.move_to(down(0.16, 0, 0.06))["status"] == "stopped" and s.current_path() is None


def _station_yaml(tmp_path, text):
    f = tmp_path / "station.yaml"
    f.write_text("drivers:\n  system-info: true\n" + text)
    return {"station": {"config": str(f)}}


def test_load_work_area_from_station_yaml(tmp_path):
    wa = load_work_area(_station_yaml(tmp_path, "work-area:\n  radius-m: 0.3\n  center-m: [0.01, 0, 0]\n"))
    assert wa.radius_m == 0.3 and wa.center_m == (0.01, 0.0, 0.0) and wa.source.endswith("station.yaml")
    assert wa.contains([0.31, 0, 0]) and not wa.contains([0.32, 0, 0])
    assert load_work_area(_station_yaml(tmp_path, "work-area:\n  radius-m: 0.3\n")).center_m == (0.0, 0.0, 0.0)
    assert load_work_area(_station_yaml(tmp_path, "")) is None
    assert load_work_area({"station": {"config": str(tmp_path / "missing.yaml")}}) is None


@pytest.mark.parametrize("text", ["work-area:\n  radius-m: 0\n", "work-area:\n  radius-m: abc\n",
                                  "work-area:\n  radius: 0.3\n", "work-area:\n  radius-m: 0.3\n  center-m: [0, 0]\n"])
def test_bad_work_area_raises(tmp_path, text):
    with pytest.raises(ValueError):
        load_work_area(_station_yaml(tmp_path, text))


def test_the_station_yaml_in_this_repo_sets_a_work_area_the_ready_pose_fits_in():
    wa = load_work_area(CFG)
    ready = np.r_[np.radians(CFG["poses"]["ready"]["joints_deg"]), 0.0]
    assert wa is not None and wa.contains(MODEL.tcp(ready)[:3, 3])
    for name in ("home", "above_table", "view"):
        assert wa.contains(CFG["poses"][name][:3]), name
