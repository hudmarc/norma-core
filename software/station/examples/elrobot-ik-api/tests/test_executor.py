"""The executor on simulated servos (tests/sim.py), at DEFAULT settings, in virtual time.

Covers: synchronized arrival through the service, hold-before-energize (BUG 3) command order, and every stop
rule of the execution monitor with fault injection. OFFLINE: the servo model is an assumption (see sim.py).
"""
import logging
import math

import pytest

from elrobot_ik.calibration.mapper import MotorMapper
from elrobot_ik.config import Settings
from elrobot_ik.motion_profile import deviation_from_line
from elrobot_ik.service import ArmService
from elrobot_ik.station import registers as R
from tests.helpers import goal_steps, is_goal_write
from tests.sim import SimStation

K = 4096 / 360.0
# The execution monitor (stop rules during a move), the supply refusal and the heavy-joint accel budget were removed
# with the executor revert of 2026-12-06 05:38 (18ecba6: its 5 deg tracking rule stopped the real arm, whose loaded
# joints lag 5-11 deg). Comms/voltage/temperature/status/torque stops now come from the telemetry watchdog
# (tools/motion/telemetry_logger.py --hold-on-stop). Kept, skipped, for when a monitor comes back.
REVERTED = pytest.mark.skip(reason="execution monitor reverted 05:38 (18ecba6); the telemetry watchdog holds instead")
START = [2048] * 8
# a large arm move (J1..J7), gripper not commanded
GOALS = {1: 2048 + 400, 2: 2048 - 300, 3: 2048 + 550, 4: 2048 + 60, 5: 2048 - 200, 6: 2048 + 250, 7: 2048 + 700}


def make(model, solver, settings: Settings | None = None, **station_kw):
    st = SimStation(list(START), **station_kw)
    svc = ArmService(st, model, solver, MotorMapper(model.joint_limits), settings or Settings())
    st.attach(svc)
    return svc, st


async def execute(svc, goals=GOALS, speed=600, accel=30):
    bus = svc.resolve("F1")
    async with svc._exclusive("F1") as ticket:
        return await svc._execute(bus, dict(goals), speed, accel, ticket)


def goal_writes(st):
    return [c for c in st.st3215_commands if is_goal_write(c)]


def path_deviation_deg(st, goals, start=START):
    ids = sorted(goals)
    n = min(len(st.servos[i].trace) for i in ids)
    pts = [[st.servos[i].trace[k][2] / K for i in ids] for k in range(n)]
    return deviation_from_line(pts, [start[i - 1] / K for i in ids], [goals[i] / K for i in ids])


# -- synchronized execution -------------------------------------------------------------------------------------

SYNC = Settings(sync_joints=True)  # synchronized joints are a setting (off by default since 7e87fc1)


async def test_synchronized_move_reaches_on_the_straight_line(model, solver):
    svc, st = make(model, solver, SYNC)
    out = await execute(svc)
    assert out.status == "reached", out
    assert path_deviation_deg(st, GOALS) < 0.5
    # the lead (J7, 700 steps at 600 steps/s, 3000 steps/s^2: 1.37 s) sets the pace; "reached" counts from
    # within arrival_tolerance_steps of the goals
    assert out.duration_ms == pytest.approx(1300, abs=100)


async def test_synchronized_move_with_sag_and_lag_stays_on_the_line_and_is_not_stopped(model, solver):
    """P-only sag (25-29 steps measured) and tracking lag must not trip the 5 deg tracking rule; the nudges
    then take out the sag."""
    svc, st = make(model, solver, SYNC, lag_tau_s=0.03)
    st.servos[2].sag, st.servos[3].sag = 29, 25
    out = await execute(svc)
    assert out.status == "reached", out
    assert len(goal_writes(st)) == 2  # the move, one nudge
    # the setpoints run the straight line; the joints themselves sit off it by the static sag only
    # (29 and 25 steps on J2/J3 = 3.4 deg), not by the shape of the move
    ids = sorted(GOALS)
    t_nudge = st.sent_at[next(k for k, b in enumerate(st.sent) if b is not None and goal_steps(b) and goal_steps(b) != GOALS
                             and st.sent_at[k] > 0)]
    n = sum(1 for t, _, _ in st.servos[1].trace if t < t_nudge)  # the move itself, before the sag nudge
    sp = [[st.servos[i].trace[k][1] / K for i in ids] for k in range(n)]
    assert deviation_from_line(sp, [2048 / K] * 7, [GOALS[i] / K for i in ids]) < 0.5
    assert path_deviation_deg(st, GOALS) < math.hypot(29, 25) / K + 0.1


async def test_sag_nudge_of_a_slow_follower_is_replanned_not_crawled(model, solver):
    """J2 is a tiny follower (20 steps while J7 moves 700: ~17 steps/s, accel 1 LSB). Its 29-step sag nudge
    must not crawl at those registers (and be mistaken for settled half way)."""
    goals = {2: 2048 + 20, 7: 2048 + 700}
    svc, st = make(model, solver, SYNC)  # the sync_joints registers are what made these fail
    st.servos[2].sag = 29
    out = await execute(svc, goals)
    assert out.status == "reached", out
    assert len(goal_writes(st)) == 2  # the move and exactly one nudge
    assert abs(st.servos[2].pos - goals[2]) <= Settings().arrival_tolerance_steps


async def test_superseding_a_move_in_flight_stops_it_before_new_registers(model, solver):
    """J1 is the fast lead of move A; move B, sent mid-flight, makes J1 a tiny follower (accel 1 LSB). Writing
    B's registers onto a joint still at ~600 steps/s would need ~1800 steps to stop it."""
    import asyncio

    svc, st = make(model, solver, SYNC)  # the sync_joints registers are what made these fail
    a = asyncio.create_task(execute(svc, {1: 2048 + 900, 7: 2048 + 100}))
    while st.now < 0.6:
        await asyncio.sleep(0)
    j1_at_switch = st.servos[1].pos
    b = await execute(svc, {1: round(j1_at_switch) + 10, 7: 2048 - 600})
    assert (await a).status == "unknown"
    assert b.status == "reached", b
    overshoot = max(p for t, _, p in st.servos[1].trace if t >= 0.6) - j1_at_switch
    assert overshoot < 120  # decelerated under A's registers (~60 steps at 600 steps/s, 3000 steps/s^2)


async def test_uniform_registers_would_have_bent_the_same_move(model, solver):
    """Before: one speed/accel for all motors. The same move on the same simulated servos."""
    st = SimStation(list(START))
    for i, g in GOALS.items():
        s = st.servos[i]
        s.speed_reg, s.accel_reg, s.goal = 600, 30, g
    st.advance(2.0)
    assert path_deviation_deg(st, GOALS) > 10.0


# -- power: low accelerations on a ~4 A adapter ------------------------------------------------------------------

async def test_requested_accel_is_capped_per_move(model, solver):
    svc, st = make(model, solver)
    await execute(svc, speed=600, accel=100)
    accel = next(c for c in st.st3215_commands if c.sync_write.address == R.ADDR_ACCEL)
    assert max(m.value[0] for m in accel.sync_write.motors) == Settings().max_accel == 30


@REVERTED
async def test_heavy_joint_accel_budget_slows_the_whole_move_and_keeps_it_straight(model, solver):
    st = SimStation(list(START))
    svc = ArmService(st, model, solver, MotorMapper(model.joint_limits), Settings(heavy_accel_budget=20))
    st.attach(svc)
    out = await execute(svc, speed=600, accel=30)
    assert out.status == "reached", out
    accel = next(c for c in st.st3215_commands if c.sync_write.address == R.ADDR_ACCEL)
    regs = {m.motor_id: m.value[0] for m in accel.sync_write.motors}
    assert regs[2] + regs[3] + regs[4] <= 20  # J2-J4 never accelerate harder than the budget together
    assert max(regs.values()) < 30  # the whole move was scaled down ...
    assert path_deviation_deg(st, GOALS) < 0.5  # ... and still runs the straight line


# -- BUG 3: hold limp motors before anything energizes them -----------------------------------------------------

async def test_limp_motors_with_stale_goals_are_held_in_place_before_torque(model, solver):
    """After a Freeze every goal register read 0 with torque off. The executor must write goal := present to
    those motors first (that write energizes them in place), then torque/speed/accel, then the goals."""
    svc, st = make(model, solver, torque=False, goals=[0] * 8)
    out = await execute(svc)
    assert out.status == "reached", out
    servo_batches = [b for b in st.sent if b and not hasattr(b[0], "type")]
    hold, setup, goal = servo_batches[:3]
    assert [c.sync_write.address for c in hold] == [R.ADDR_GOAL_POSITION]
    # present, not the stale 0 - for every limp motor, the uncommanded gripper included (all 8 must hold
    # before the first target: torque readback rule)
    assert goal_steps(hold) == {**{i: 2048 for i in GOALS}, 8: round(st.servos[8].pos) % 4096}
    assert [c.sync_write.address for c in setup] == [R.ADDR_TORQUE_ENABLE, R.ADDR_GOAL_SPEED, R.ADDR_ACCEL]
    assert goal_steps(goal) == GOALS
    # nothing moved before the real goal write: no jump towards the stale goal 0
    t_goal = st.sent_at[st.sent.index(goal)]
    for i in GOALS:
        assert all(abs(p - 2048) < 1 for t, _, p in st.servos[i].trace if t <= t_goal)
    # the uncommanded gripper is held where it is: energized in place, never driven toward its stale goal 0
    assert st.servos[8].torque is True and st.servos[8].goal == round(st.servos[8].pos) % 4096


async def test_the_simulator_reproduces_the_stale_goal_jump(model, solver):
    """Sanity check of the model: torque-on with a stale goal register drives the joint to it."""
    st = SimStation(list(START), torque=False, goals=[0] * 8)
    st.servos[3].write(R.ADDR_TORQUE_ENABLE, b"\x01")
    st.advance(1.0)
    assert st.servos[3].pos < 100


# -- stop rules (fault injection) -------------------------------------------------------------------------------

def hold_goals(st):
    """The goals of the last goal write (the hold after a stop)."""
    return goal_steps(goal_writes(st)[-1:])


def assert_held_at_present(st, fault_time, tol=40):
    held = hold_goals(st)
    assert set(held) == set(GOALS)  # commanded motors only (gripper not commanded: untouched)
    for i, g in held.items():
        pos = next(p for t, _, p in st.servos[i].trace if t >= fault_time) if fault_time is not None else st.servos[i].pos
        assert g == pytest.approx(pos, abs=tol), i


@REVERTED
async def test_tracking_error_stops_and_holds_the_blocked_joint_where_it_is(model, solver, caplog):
    svc, st = make(model, solver)
    st.servos[3].block = (2048, 2048 + 150)  # J3 hits something 150 steps (13 deg) into its 550-step move
    caplog.set_level(logging.WARNING)
    out = await execute(svc)
    assert out.status == "stalled"
    assert out.reason.startswith("tracking: motor 3"), out.reason
    held = hold_goals(st)
    assert held[3] == 2048 + 150  # not pushed on: held where it stopped
    assert all(abs(held[i] - round(st.servos[i].pos)) <= 40 for i in held)
    assert "motion stopped: kind=tracking" in caplog.text
    # stopped soon after the error passed 5 deg (~57 steps): within ~0.2 s + 3 samples of debounce
    assert out.duration_ms < 1000


@REVERTED
async def test_voltage_dip_stops_and_holds(model, solver):
    svc, st = make(model, solver)
    st.at(0.4, lambda s: setattr(s.servos[6], "voltage_v", 9.8))
    out = await execute(svc)
    assert out.status == "stalled" and out.reason.startswith("voltage_low: motor 6"), out.reason
    assert_held_at_present(st, None)
    assert all(s.torque for s in st.servos.values() if s.id in GOALS)  # never switched off


@REVERTED
async def test_low_supply_refuses_to_start_but_a_single_outlier_does_not(model, solver):
    from elrobot_ik.service import ServiceError

    svc, st = make(model, solver)
    for s in st.servos.values():
        s.voltage_v = 9.6  # adapter at its current limit / a leader arm
    st.advance(0.02)
    with pytest.raises(ServiceError) as e:
        await execute(svc)
    assert e.value.status == 409 and e.value.code == "motor_error" and e.value.extra["motors"] == list(range(1, 9))
    assert goal_writes(st) == []  # nothing energized or moved

    svc, st = make(model, solver)
    st.outliers[6] = [{R.ADDR_PRESENT_VOLTAGE: 96}]
    st.advance(0.02)  # the outlier is the newest sample when the move starts
    out = await execute(svc)
    assert out.status == "reached", out


async def test_isolated_register_outliers_do_not_stop_a_move(model, solver):
    """Measured: J6/J7/gripper report single-sample 0x3E/0x3F outliers (10.4 V, 46 C, ...). Two consecutive
    bad samples are still not three: no stop."""
    svc, st = make(model, solver)
    st.at(0.3, lambda s: s.outliers.update({6: [{R.ADDR_PRESENT_VOLTAGE: 98}], 7: [{R.ADDR_PRESENT_TEMPERATURE: 70}] * 2,
                                            8: [{R.ADDR_PRESENT_VOLTAGE: 0}] * 2}))
    out = await execute(svc)
    assert out.status == "reached", out


@REVERTED
async def test_overload_status_bit_stops_but_the_benign_voltage_bit_does_not(model, solver):
    svc, st = make(model, solver)
    for s in st.servos.values():
        s.status = R.STATUS_VOLTAGE_BIT  # 12.4 V over the restored 12.0 V EEPROM limit: set on every servo
    out = await execute(svc)
    assert out.status == "reached", out

    svc, st = make(model, solver)
    st.at(0.5, lambda s: setattr(s.servos[2], "status", 0x20))
    out = await execute(svc)
    assert out.status == "stalled" and out.reason.startswith("status: motor 2 status 0x20 (overload)"), out.reason
    assert_held_at_present(st, None)


@REVERTED
async def test_overheat_stops(model, solver):
    svc, st = make(model, solver)
    st.at(0.3, lambda s: setattr(s.servos[7], "temperature_c", 65))
    out = await execute(svc)
    assert out.status == "stalled" and out.reason.startswith("overheat: motor 7"), out.reason


@REVERTED
async def test_torque_drop_on_a_holding_joint_is_a_collapse_stop(model, solver):
    svc, st = make(model, solver)

    def collapse(s):
        s.servos[2].torque = False
        s.servos[2].fall_speed = -300.0  # falls under gravity

    st.at(0.4, collapse)
    out = await execute(svc)
    assert out.status == "stalled" and out.reason.startswith("torque_lost: motor 2"), out.reason
    held = hold_goals(st)
    assert held[2] == pytest.approx(st.servos[2].pos, abs=30)  # held where it fell, not dragged back up
    assert st.servos[2].torque is True  # the hold's goal write re-energized it in place (measured behavior)


async def test_torque_drop_on_a_motor_that_was_never_holding_is_ignored(model, solver):
    svc, st = make(model, solver)
    st.servos[8].torque = False  # gripper limp at the start and not commanded
    st.advance(0.05)
    out = await execute(svc)
    assert out.status == "reached", out
    # the limp, uncommanded gripper is only held in place (goal := its present position, which energizes it for the
    # torque readback rule); it is never given a target
    assert all(goal_steps([w]).get(8, 2048) == 2048 for w in goal_writes(st))


@REVERTED
async def test_frame_gap_stops_on_the_validated_path(model, solver):
    svc, st = make(model, solver)
    st.at(0.5, lambda s: setattr(s, "publishing", False))
    out = await execute(svc)
    assert out.status == "unknown" and out.reason.startswith("comms_lost: no station frame"), out.reason
    held = hold_goals(st)
    # no fresh data: each motor is held at its expected profile point, which lies on the straight path
    fracs = [(held[i] - 2048) / (GOALS[i] - 2048) for i in GOALS]
    assert all(0.0 < f < 1.0 for f in fracs)
    assert max(fracs) - min(fracs) < 0.05  # the same path parameter for every joint


@REVERTED
async def test_one_motor_not_refreshed_is_comms_lost(model, solver):
    svc, st = make(model, solver)
    st.at(0.3, lambda s: s.frozen_samples.add(5))
    out = await execute(svc)
    assert out.status == "unknown" and out.reason.startswith("comms_lost: no new sample of motor 5"), out.reason
    t_stop = st.sent_at[-1]
    # its last fresh sample is from 0.28 s: stopped ~100 ms after that (+ one poll)
    assert 0.37 <= t_stop <= 0.45  # absolute virtual time (the torque readback delays the goal write by 80 ms)


def goal_writes_batch(st):
    return next(b for b in st.sent if any(is_goal_write(c) for c in b) and goal_steps(b) == GOALS)


@REVERTED
async def test_consecutive_failed_reads_stop_and_never_hold_at_zero(model, solver):
    svc, st = make(model, solver)
    st.at(0.4, lambda s: s.read_errors.add(4))
    out = await execute(svc)
    assert out.status == "unknown" and out.reason.startswith("read_failed: motor 4: 3 consecutive failed reads"), out.reason
    held = hold_goals(st)
    assert 2048 < held[4] <= GOALS[4]  # last valid position / profile point, never the decoded 0


async def test_a_single_failed_read_is_tolerated(model, solver):
    svc, st = make(model, solver)

    def one_bad_read(s):
        s.read_errors.add(4)
        s.at(0.02, lambda s2: s2.read_errors.discard(4))

    st.at(0.4, one_bad_read)
    out = await execute(svc)
    assert out.status == "reached", out


@REVERTED
async def test_missing_motor_stops(model, solver):
    svc, st = make(model, solver)
    st.at(0.4, lambda s: s.missing.add(7))
    out = await execute(svc)
    assert out.status == "unknown" and out.reason.startswith("motor_missing"), out.reason


@REVERTED
async def test_goal_readback_mismatch_stops(model, solver):
    """A goal write the servo did not take (J2 keeps its old goal). J2's own move is small (30 steps), so the
    tracking rule cannot see it; the readback rule does, after its grace period."""
    goals = {**GOALS, 2: 2048 + 30}
    svc, st = make(model, solver)
    real_write = st.servos[2].write
    st.servos[2].write = lambda addr, value: None if addr == R.ADDR_GOAL_POSITION else real_write(addr, value)
    out = await execute(svc, goals)
    assert out.status == "stalled" and out.reason.startswith("readback: motor 2 reads goal 2048"), out.reason
    assert 300 <= out.duration_ms <= 500


async def test_no_hold_is_written_for_a_superseded_motion(model, solver):
    svc, st = make(model, solver)
    st.at(0.3, lambda s: svc._tickets.__setitem__("F1", svc._tickets["F1"] + 1))  # a newer command took over
    st.at(0.31, lambda s: setattr(s.servos[2], "status", 0x20))
    out = await execute(svc)
    assert out.status == "unknown"
    assert goal_steps(goal_writes(st)[-1:]) == GOALS  # the last goal write is the move itself, no hold


async def test_hold_endpoint_skips_motors_whose_last_read_failed(model, solver):
    svc, st = make(model, solver)
    st.read_errors.add(3)
    st.advance(0.05)
    res = await svc.hold("F1")
    written = hold_goals(st)
    assert 3 not in written and res["goal_steps"][2] == -1
    assert sorted(written) == [1, 2, 4, 5, 6, 7, 8]
