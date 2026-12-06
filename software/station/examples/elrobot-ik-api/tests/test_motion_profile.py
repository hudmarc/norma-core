"""Synchronized per-motor profiles: register values, arrival, and the executed path vs the straight line.

Deviation numbers are from the simulated servos in tests/sim.py (trapezoid setpoint per servo with its own
Goal Speed / Acc registers, Acc = 100 steps/s^2 per LSB, no load). OFFLINE model results, not hardware.
"""
import math

import pytest

from elrobot_ik.motion_profile import (
    AxisProfile,
    deviation_from_line,
    executed_path,
    executed_path_steps,
    plan_sync,
    plan_uniform,
    trapezoid_duration,
)
from tests.sim import SimStation

K = 4096 / 360.0  # steps per degree

# Representative moves (joint deltas J1..J7 in degrees, speed, accel as the API receives them)
MOVES = {
    "pick_lateral_300_10": ([40, 15, -25, 5, 0, 30, 2], 300, 10),  # robot-pick's speed/accel
    "big_600_30": ([-20, 30, 45, -10, 20, -15, 90], 600, 30),  # API defaults
    "small_300_10": ([3, 1, -2, 0, 0, 0.5, 0], 300, 10),
    "descent_200_10": ([0, 6, 8, -2, 0, 0, 0], 200, 10),  # the AGENTS.md first-move speeds
    "wrist_heavy_600_30": ([5, 2, 3, 1, 60, 4, 120], 600, 30),
}

# Max deviation (deg, joint-space distance from the straight segment) measured in the simulator:
# uniform (old: one speed/accel for all) vs synchronized (new), speed quantum 1 step/s.
EXPECTED = {
    "pick_lateral_300_10": (9.19, 0.28),
    "big_600_30": (27.41, 0.21),
    "small_300_10": (0.59, 0.05),
    "descent_200_10": (1.26, 0.08),
    "wrist_heavy_600_30": (25.83, 0.29),
}


def _move(name):
    deg, speed, accel = MOVES[name]
    goals = {i + 1: int(round(2048 + d * K)) for i, d in enumerate(deg)}
    return {i: 2048 for i in goals}, goals, speed, accel


def simulate(start, goals, plan, **servo_kw):
    """Run the plan on the simulated servos; returns (deviation deg, per-motor setpoint arrival times)."""
    st = SimStation([start[i] for i in range(1, 8)] + [2048], **servo_kw)
    for i in goals:
        s = st.servos[i]
        s.speed_reg, s.accel_reg, s.goal = plan.speeds[i], plan.accels[i], goals[i]
    st.advance(plan.duration + 0.5)
    ids = sorted(goals)
    n = len(st.servos[1].trace)
    pts = [[st.servos[i].trace[k][2] / K for i in ids] for k in range(n)]
    dev = deviation_from_line(pts, [start[i] / K for i in ids], [goals[i] / K for i in ids])
    arrival = {i: next(t for t, sp, _ in st.servos[i].trace if sp == goals[i]) for i in ids if goals[i] != start[i]}
    return dev, arrival


@pytest.mark.parametrize("name", list(MOVES))
def test_synchronized_registers_keep_the_executed_path_on_the_straight_line(name):
    start, goals, speed, accel = _move(name)
    old_dev, _ = simulate(start, goals, plan_uniform(start, goals, speed, accel))
    plan = plan_sync(start, goals, speed, accel)
    new_dev, arrival = simulate(start, goals, plan)
    want_old, want_new = EXPECTED[name]
    assert old_dev == pytest.approx(want_old, abs=0.05)
    assert new_dev == pytest.approx(want_new, abs=0.05)
    assert new_dev < 0.5  # synchronized: well inside the 5 deg collision-check sampling
    # Every joint moving more than 5 deg arrives within 3 % of the planned duration. Slower followers can
    # be off by up to ~0.15 s (integer speed register), over a few degrees: covered by the deviation bound.
    for i, t in arrival.items():
        if abs(goals[i] - start[i]) > 5 * K:
            assert t == pytest.approx(plan.duration, rel=0.03), i


def test_register_values_are_never_zero_and_respect_the_lead():
    """0 in Goal Speed or Acc means 'unlimited' on Feetech servos: a tiny ratio must never round to 0."""
    for name in MOVES:
        start, goals, speed, accel = _move(name)
        plan = plan_sync(start, goals, speed, accel)
        assert all(1 <= v <= speed for v in plan.speeds.values())
        assert all(1 <= a <= accel for a in plan.accels.values())
        lead = max(goals, key=lambda i: abs(goals[i] - start[i]))
        assert (plan.speeds[lead], plan.accels[lead]) == (speed, accel)


def test_arrival_times_match_despite_accel_quantization():
    # 1000-step lead at accel 10 (1000 steps/s^2); a 150-step joint needs 1.5 LSB -> 2, speed solved for T
    plan = plan_sync({1: 0, 2: 0}, {1: 1000, 2: 150}, 300, 10)
    assert plan.accels == {1: 10, 2: 2}
    T1, T2 = plan.profiles[1].duration, plan.profiles[2].duration
    assert T2 == pytest.approx(T1, rel=0.01)


def test_tiny_moves_below_the_api_speed_minimum_are_synchronized_not_clamped_to_100():
    start, goals, speed, accel = _move("wrist_heavy_600_30")
    plan = plan_sync(start, goals, speed, accel)
    assert min(plan.speeds.values()) < 100  # followers run below SPEED_RANGE's floor (it bounds the lead only)
    floored = plan_sync(start, goals, speed, accel, min_speed=50)
    assert min(floored.speeds.values()) == 50
    dev_floor50, _ = simulate(start, goals, floored)
    assert dev_floor50 == pytest.approx(3.68, abs=0.05)  # what a 50 steps/s floor would cost on this move


def test_speed_quantization_sensitivity():
    """If the servo quantized Goal Speed to 50 steps/s (unverified), slow followers would drift off the line."""
    start, goals, speed, accel = _move("big_600_30")
    dev, _ = simulate(start, goals, plan_sync(start, goals, speed, accel), speed_quantum=50)
    assert dev == pytest.approx(3.37, abs=0.05)


def test_axis_profile_closed_form_matches_the_stepping_servo_model():
    st = SimStation([1000] * 8)
    s = st.servos[1]
    s.speed_reg, s.accel_reg, s.goal = 300, 7, 1900
    prof = AxisProfile(1000, 1900, 300, 700)
    st.advance(prof.duration + 0.2)
    for t, sp, _ in s.trace[::50]:
        assert sp == pytest.approx(prof.position(t), abs=1.0)
    assert prof.duration == pytest.approx(trapezoid_duration(900, 300, 700))
    tri = AxisProfile(0, 100, 1000, 1000)  # never reaches 1000 steps/s
    assert tri.duration == pytest.approx(2 * math.sqrt(0.1)) and tri.position(tri.duration / 2) == pytest.approx(50)


def test_executed_path_returns_the_time_sampled_joint_path():
    q0 = [0.0, 0.2, -0.1]
    q1 = [0.5, 0.2, 0.3]
    k = 4096 / (2 * math.pi)
    start = {i + 1: q0[i] * k for i in range(3)}
    goals = {i + 1: q1[i] * k for i in range(3)}
    plan = plan_sync(start, goals, 300, 10)
    speeds = [plan.speeds[i] for i in (1, 2, 3)]
    accels = [plan.accels[i] for i in (1, 2, 3)]
    path = executed_path(q0, q1, speeds, accels, 0.02)
    assert path[0][0] == 0.0 and path[0][1] == pytest.approx(q0)
    assert path[-1][1] == pytest.approx(q1)
    assert path[-1][0] == pytest.approx(plan.duration, rel=0.02)
    assert all(b[0] - a[0] <= 0.02 + 1e-9 for a, b in zip(path, path[1:]))
    assert deviation_from_line([q for _, q in path], q0, q1) < math.radians(0.3)
    # the same registers for every joint (the old behavior) leave the line
    bent = executed_path(q0, q1, [300] * 3, [10] * 3, 0.02)
    assert deviation_from_line([q for _, q in bent], q0, q1) > math.radians(2.5)
    # steps variant: per-joint setpoints in steps
    raw = executed_path_steps([0, 0], [100, 0], [100, 100], [5, 5], 0.05)
    assert raw[-1][1] == [100.0, 0.0]
