"""Regression tests from the motion-safety review (2026-12-06), written against the code as it was then.

Each known bug is a strict xfail: the test FAILS today (the bug) and is expected to PASS once the fix lands, at which
point pytest reports XPASS(strict) as a failure: remove the xfail marker then. The non-xfail tests next to them pin
the ground truth each xfail relies on, and check the helpers accept the fixed behaviour.

  bug 1  registers.ADDR_STATUS = 0x40, but the ST3215 status register is 0x41 (drivers/st3215 memory.rs):
         overload/overheat/voltage trips are invisible to the service.
  bug 2  _execute writes ONE speed/accel to every joint: joints arrive at different times, so the executed path
         leaves the straight joint path that _check_path validated.
  bug 3  _execute switches torque on before writing the new goal: a servo whose goal register is stale jumps to
         it the moment torque comes on.
  bug 5  ElrobotModel._prune_ignored_collision_pairs removes the wrong pairs (removing while iterating over
         Boost.Python proxies into the pair vector): 29 real pairs vanish, among them Gripper_Jaw_01<->table and
         ST3215_8<->table, so the IK filter and the path check cannot see jaw 01 enter the table.
(bug 4 is robot-pick's SafeArm: robot-pick/tests/test_regression_clearance.py.)

Offline: fake station clients only, no network, no hardware.
"""
import math
import re
import time
from pathlib import Path

import numpy as np
import placo
import pytest

from elrobot_ik.calibration.mapper import MotorMapper, step_distance
from elrobot_ik.config import Settings
from elrobot_ik.kinematics.model import ElrobotModel, _body_link, _quiet_stdout
from elrobot_ik.kinematics.transforms import make_transform, rpy_to_rotation
from elrobot_ik.service import ArmService, ServiceError
from elrobot_ik.station import registers as R
from elrobot_ik.station.arms import parse_frame
from elrobot_ik.station.proto import st3215_pb2
from tests.helpers import (
    CAL_MAX,
    CAL_MIN,
    FakeStationClient,
    is_goal_write,
    make_bus_state,
    make_elrobot_bus,
    make_frame,
    make_motor_state,
    make_service,
)

REPO = Path(__file__).resolve().parents[5]
MEMORY_RS = REPO / "software" / "drivers" / "st3215" / "src" / "protocol" / "memory.rs"
TORQUE, ACCEL, GOAL, GOAL_SPEED = 0x28, 0x29, 0x2A, 0x2E
STATUS_0x41 = 0x41  # the driver's Status register (the value the fix must use)


def DOWN(x, y, z):
    return make_transform(rpy_to_rotation(-math.pi / 2, 0.0, 0.0), (x, y, z))


def snapshot(position=2048, *, status=0, async_flag=0, torque=True, voltage_v=12.3) -> bytes:
    """A 0x47-byte ST3215 register snapshot written by address, independent of registers.ADDR_STATUS."""
    buf = bytearray(R.SNAPSHOT_SIZE)
    buf[0x38:0x3A] = position.to_bytes(2, "little")
    buf[0x3E] = round(voltage_v * 10)
    buf[0x28] = int(torque)
    buf[0x40] = async_flag
    buf[0x41] = status
    return bytes(buf)


# -- bug 1: status register address ------------------------------------------------------------------------------------

def test_driver_defines_status_at_0x41():
    """Ground truth: the station's ST3215 driver names 0x41 the status register."""
    m = re.search(r"^\s*Status\s*=>\s*\((0x[0-9A-Fa-f]+),\s*1,\s*\"Motor Status\"", MEMORY_RS.read_text(), re.MULTILINE)
    assert m and int(m.group(1), 16) == STATUS_0x41


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug 1: registers.ADDR_STATUS is 0x40, the driver's status register is 0x41")
def test_status_register_address_matches_the_driver():
    assert R.ADDR_STATUS == STATUS_0x41


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug 1: an overload in 0x41 is not seen (0x40 is read)")
def test_overload_bit_in_0x41_is_an_error():
    data = snapshot(status=0x20)
    assert R.has_error(data)
    assert R.status_flags(data) == ["overload"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug 1: a non-zero byte at 0x40 is read as a status error")
def test_nonzero_byte_at_0x40_is_not_an_error():
    assert not R.has_error(snapshot(status=0, async_flag=1))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug 1: the service executes on an arm whose servo tripped overload (0x41)")
async def test_execute_refuses_an_arm_with_an_overload_trip(model, solver):
    motors = [make_motor_state(i, 2048, range_min=CAL_MIN, range_max=CAL_MAX, frozen=True) for i in range(1, 9)]
    motors[2].state = snapshot(status=0x20)  # motor 3: overload protection tripped
    svc, client = make_service(model, solver, make_frame(make_bus_state("F1", motors)))
    client.arrive_at_goals()
    try:
        await svc.move_to("F1", DOWN(0.21, 0.05, 0.05), gripper=None, execute=True, speed=None, accel=None)
    except ServiceError as e:
        assert e.code == "motor_error" and e.extra["motors"] == [3]
        return
    raise AssertionError("moved an arm whose motor 3 reports overload in status register 0x41")


# -- bug 2: joints must arrive together ----------------------------------------------------------------------------------

def _trapezoid(t: float, d: float, v: float, a: float) -> float:
    """Distance covered at time t of a trapezoidal profile over d steps (servo speed v steps/s, accel a steps/s^2)."""
    D = abs(d)
    if D == 0 or t <= 0:
        return 0.0
    ta = min(v / a, math.sqrt(D / a))
    vp = a * ta
    tc = max(0.0, (D - a * ta * ta) / vp)
    total = 2 * ta + tc
    if t >= total:
        x = D
    elif t < ta:
        x = 0.5 * a * t * t
    elif t < ta + tc:
        x = 0.5 * a * ta * ta + vp * (t - ta)
    else:
        x = D - 0.5 * a * (total - t) ** 2
    return math.copysign(x, d)


class ServoSimClient(FakeStationClient):
    """A fake station whose servos move like ST3215s, in real time: a goal write (or torque coming on) starts a
    trapezoidal profile from where the motor is, at its speed (0x2E, steps/s; 0 = max) and accel (0x29, x100
    steps/s^2; 0 = max) registers. Torque off: the motor stays put. Every position read is recorded in `trace`."""

    def __init__(self, serial="F1", positions=None):
        super().__init__(make_frame(make_elrobot_bus(serial, positions)))
        self.serial = serial
        self.pos = [float(p) for p in (positions or [2048] * 8)]
        self.goal = [int(p) for p in self.pos]
        self.speed = [0] * 8
        self.accel = [0] * 8
        self.torque = [1] * 8
        self.seg: list = [None] * 8
        self.trace: list[tuple[float, list[int]]] = []

    def _advance(self, now):
        for i, s in enumerate(self.seg):
            if s is not None and self.torque[i]:
                t0, x0, d, v, a = s
                self.pos[i] = x0 + _trapezoid(now - t0, d, v, a)

    def _start(self, i, now):
        self.seg[i] = (now, self.pos[i], self.goal[i] - self.pos[i], float(self.speed[i] or 3000), (self.accel[i] or 254) * 100.0)

    async def send_commands(self, commands):
        await super().send_commands(commands)
        now = time.monotonic()
        self._advance(now)
        for c in commands:
            if not isinstance(c, st3215_pb2.Command):
                continue
            for m in c.sync_write.motors:
                i, val = m.motor_id - 1, int.from_bytes(m.value, "little")
                addr = c.sync_write.address
                if addr == TORQUE:
                    was, self.torque[i] = self.torque[i], val
                    if val and not was:
                        self._start(i, now)
                elif addr == ACCEL:
                    self.accel[i] = val
                elif addr == GOAL_SPEED:
                    self.speed[i] = val
                elif addr == GOAL:
                    self.goal[i] = val
                    self._start(i, now)

    def buses(self):
        now = time.monotonic()
        self._advance(now)
        steps = [int(round(p)) % 4096 for p in self.pos]
        self.trace.append((now, steps))
        return parse_frame(make_frame(make_elrobot_bus(self.serial, steps)))


def synchrony(trace, start, goal, min_travel=60, band=0.02) -> tuple[float, float]:
    """(arrival spread s, max progress spread) of the joints travelling >= min_travel steps, from position reads.
    Arrival: the first read from which the joint stays within `band` of its travel (>= 2 steps) of its goal: a band
    relative to the travel, so a short move does not "arrive" early just by being short. Progress spread: at each
    read, max - min of (distance covered / distance to cover) over those joints (0 = the straight joint path)."""
    movers = [i for i in range(8) if goal[i] is not None and step_distance(goal[i], start[i]) >= min_travel]
    assert len(movers) >= 2, "the test move must move at least two joints"
    t = np.array([x[0] for x in trace])
    P = np.array([[(x[1][i] - start[i]) / (goal[i] - start[i]) for i in movers] for x in trace])
    arrive = []
    for k, i in enumerate(movers):
        tol = max(2.0, band * abs(goal[i] - start[i]))
        off = np.flatnonzero(np.array([abs(x[1][i] - goal[i]) for x in trace]) > tol)
        arrive.append(t[off[-1] + 1] if len(off) and off[-1] + 1 < len(t) else t[0])
    return float(max(arrive) - min(arrive)), float((P.max(axis=1) - P.min(axis=1)).max())


def test_synchrony_measure_accepts_a_synchronized_trace():
    """The bug-2 assertion passes for joints that share one normalised profile (the fixed behaviour)."""
    start, goal = [2048] * 8, [2448, 2148, 1848, 2048, 2348, 2048, 2048, None]
    trace = [(k * 0.02, [round(s + (g - s) * min(1, k / 40)) if g is not None else s for s, g in zip(start, goal)])
             for k in range(60)]
    spread, prog = synchrony(trace, start, goal)
    assert spread < 0.05 and prog < 0.05


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="bug 2: one speed/accel for every joint: short moves finish first, off the straight joint path")
async def test_joints_arrive_together_on_the_straight_joint_path(model, solver):
    client = ServoSimClient()
    svc = ArmService(client, model, solver, MotorMapper(model.joint_limits),
                     Settings(motion_timeout_s=6.0, settle_window_s=0.3))
    start = client.buses()[0].steps()
    out = await svc.move_to("F1", DOWN(0.21, 0.05, 0.05), gripper=None, execute=True, speed=600, accel=100)
    assert out.motion.status == "reached"
    goal = out.motor_steps[:7] + [None]
    assert any(is_goal_write(c) for c in client.st3215_commands)
    spread, prog = synchrony(client.trace, start, goal)
    assert spread <= 0.10, f"joints arrived {spread * 1000:.0f} ms apart"
    assert prog <= 0.25, f"joints were {prog:.0%} apart in progress (off the straight joint path)"


# -- bug 3: goal before torque -------------------------------------------------------------------------------------------

def torque_on_before_goal(commands) -> list[int]:
    """Motors whose first torque-on write comes before any goal write for them (in send order)."""
    seen_goal, bad, on = set(), [], set()
    for c in commands:
        if not isinstance(c, st3215_pb2.Command):
            continue
        for m in c.sync_write.motors:
            if c.sync_write.address == GOAL:
                seen_goal.add(m.motor_id)
            elif c.sync_write.address == TORQUE and m.value != b"\x00" and m.motor_id not in on:
                on.add(m.motor_id)
                if m.motor_id not in seen_goal:
                    bad.append(m.motor_id)
    return bad


def test_order_check_accepts_goal_then_torque():
    from elrobot_ik.station.commands import goal_command, torque_command

    fixed = [goal_command("F1", {1: 2048, 2: 2100}), torque_command("F1", [1, 2], True), goal_command("F1", {1: 2200, 2: 2000})]
    assert torque_on_before_goal(fixed) == []
    assert torque_on_before_goal(fixed[1:]) == [1, 2]


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="bug 3: torque is switched on before the new goal is written (stale goal register -> jump)")
async def test_goal_is_written_before_torque_comes_on(model, solver):
    limp = [make_motor_state(i, 2048, range_min=CAL_MIN, range_max=CAL_MAX, frozen=True, torque=False) for i in range(1, 9)]
    svc, client = make_service(model, solver, make_frame(make_bus_state("F1", limp)))
    client.arrive_at_goals()
    out = await svc.move_to("F1", DOWN(0.21, 0.05, 0.05), gripper=None, execute=True, speed=None, accel=None)
    assert out.executed
    cmds = client.st3215_commands
    assert any(c.sync_write.address == TORQUE for c in cmds), "torque must be switched on for a limp arm"
    assert torque_on_before_goal(cmds) == []


# -- bug 5: collision pairs lost by the pruning --------------------------------------------------------------------------

Q_JAW01_IN_TABLE = np.radians([0.0, 2.3, 42.6, -14.4, -16.8, 16.2, -105.4, 25.9])  # jaw 01 ~13 mm into the table


def _pairs(robot, names) -> set[frozenset]:
    return {frozenset((_body_link(names[cp.first]), _body_link(names[cp.second]))) for cp in robot.collision_model.collisionPairs}


@pytest.fixture(scope="module")
def unpruned(model):
    return _quiet_stdout(lambda: placo.RobotWrapper(str(model.urdf_path)))


def test_unpruned_model_sees_jaw01_in_the_table(unpruned):
    """Ground truth for the xfails below: placo's own (unpruned) model reports jaw 01 touching the table here."""
    from elrobot_ik.kinematics.model import MIMIC_JOINTS, MOTOR_JOINTS

    for n, a in zip(MOTOR_JOINTS, Q_JAW01_IN_TABLE):
        unpruned.set_joint(n, float(a))
    for n, r in MIMIC_JOINTS.items():
        unpruned.set_joint(n, r * float(Q_JAW01_IN_TABLE[7]))
    unpruned.update_kinematics()
    hits = {frozenset((_body_link(c.bodyA), _body_link(c.bodyB))) for c in unpruned.self_collisions(False)}
    assert frozenset(("Gripper_Jaw_01_v1_1", "table_surface")) in hits


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="bug 5: _prune_ignored_collision_pairs removes real pairs (jaw 01 / gripper servo vs table, ...)")
def test_pruning_keeps_every_pair_that_is_not_ignored(model, unpruned):
    names = [g.name for g in model.robot.collision_model.geometryObjects]
    before, after = _pairs(unpruned, names), _pairs(model.robot, names)
    lost = {tuple(sorted(p)) for p in before - after if not ElrobotModel._is_ignored_pair(*sorted(p))}
    assert lost == set()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug 5: the service's model does not see jaw 01 in the table")
def test_service_model_sees_jaw01_in_the_table(model):
    pairs = {frozenset(p) for p in model.collisions(list(Q_JAW01_IN_TABLE)).table_pairs}
    assert frozenset(("Gripper_Jaw_01_v1_1", "table_surface")) in pairs
