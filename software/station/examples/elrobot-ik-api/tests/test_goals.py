"""POST /arms/{id}/goals: synchronized joint goals without waiting (blending), on a fake station."""
import pytest
from fastapi.testclient import TestClient

from elrobot_ik.api.app import create_app
from elrobot_ik.service import ServiceError
from elrobot_ik.station import registers as R
from tests.helpers import goal_steps, make_elrobot_bus, make_frame, make_service

READY = [0.0, 0.48, -0.12, -0.05, 0.0, 1.26, 0.0]  # gripper down, clear of the table
UP = [0.1, 0.40, -0.10, -0.05, 0.0, 1.20, 0.1]
UP2 = [0.3, 0.30, -0.10, 0.0, 0.0, 1.20, 0.1]


def frame(serial="F1", positions=None, torque=True):
    bus = make_elrobot_bus(serial, positions=positions)
    if not torque:
        for m in bus.motors:
            m.state = m.state[:R.ADDR_TORQUE_ENABLE] + b"\x00" + m.state[R.ADDR_TORQUE_ENABLE + 1:]
    return make_frame(bus)


def at(svc, angles):
    """A frame with the fake arm standing at `angles` (7 joints; gripper at 2048)."""
    bus = svc.client.buses()[0]
    steps = [svc.mapper.angle_to_steps(k, a, bus.motor(k + 1)) for k, a in enumerate(angles)] + [2048]
    return make_frame(make_elrobot_bus("F1", positions=steps))


def addresses(client):
    return [c.sync_write.address for c in client.st3215_commands]


async def test_goals_without_wait_return_sent_and_write_synced_registers(model, solver):
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    out = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False)
    assert out["motion"]["status"] == "sent"
    # all motors already hold torque: no torque-on (and no 80 ms readback wait), speeds + accels, then the goal
    assert addresses(client) == [R.ADDR_GOAL_SPEED, R.ADDR_ACCEL, R.ADDR_GOAL_POSITION]
    goals = goal_steps(client.st3215_commands)
    assert sorted(goals) == [1, 2, 3, 4, 5, 6, 7]  # never the gripper
    assert out["goal_steps"] == [goals[i] for i in range(1, 8)]
    lead = max(range(7), key=lambda k: abs(out["goal_steps"][k] - client.buses()[0].motor(k + 1).steps))
    assert out["speeds"][lead] == 450 and max(out["speeds"]) == 450
    assert all(20 <= v <= 450 for v in out["speeds"]) and out["accels"] == [10] * 7 and out["duration_s"] > 0
    assert out["motion"]["duration_ms"] < 60


async def test_goals_energize_limp_motors_in_place_and_read_torque_back(model, solver):
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    held = at(svc, READY)
    client.set_frame(frame(positions=client.buses()[0].steps(), torque=False))
    client.on_send = lambda cmds: client.set_frame(held) if any(
        c.sync_write.address == R.ADDR_TORQUE_ENABLE for c in cmds if hasattr(c, "sync_write")) else None
    out = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False)
    assert out["motion"]["status"] == "sent"
    # goal := present first (energizes in place), then torque-on + registers, readback, then the target
    assert addresses(client) == [R.ADDR_GOAL_POSITION, R.ADDR_TORQUE_ENABLE, R.ADDR_GOAL_SPEED, R.ADDR_ACCEL,
                                 R.ADDR_GOAL_POSITION]


async def test_goals_with_wait_arrive(model, solver):
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    client.arrive_at_goals()
    out = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=True)
    assert out["motion"]["status"] == "reached"


async def test_goals_outside_limits_or_into_the_table_are_refused_before_writing(model, solver):
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    with pytest.raises(ServiceError) as e:
        await svc.drive_joints("F1", [0, 0, 0, 0, 0, 9.0, 0], speed=450, accel=10, wait=False)
    assert e.value.code == "limit_violation"
    with pytest.raises(ServiceError) as e:
        await svc.drive_joints("F1", [0, 1.4, 0.4, 0.6, 0, 0.0, 0], speed=450, accel=10, wait=False)  # folded into the table
    assert e.value.code == "collision"
    assert client.st3215_commands == []


async def test_a_goal_after_a_hold_is_refused(model, solver):
    """A HOLD (watchdog, operator) between two goals of one blended motion ends it: the next goal is refused."""
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    first = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False)
    second = await svc.drive_joints("F1", UP2, speed=450, accel=10, wait=False, after_ticket=first["ticket"])
    assert second["motion"]["status"] == "sent"  # nothing else took the arm: the blend goes on
    await svc.hold("F1")
    n = len(client.st3215_commands)
    with pytest.raises(ServiceError) as e:
        await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False, after_ticket=second["ticket"])
    assert e.value.status == 409 and e.value.code == "superseded"
    assert len(client.st3215_commands) == n  # nothing written after the HOLD


async def test_blend_point_goal_on_simulated_servos_arrives_together_without_overshoot(model, solver):
    """Segment 1 turns J1; at 85 % of it the next goal (J1 unchanged, J2/J4 move) is sent. J1 still owes its
    leftover: it must get a speed for that leftover (not crawl) and keep its acceleration (not overshoot)."""
    from elrobot_ik.calibration.mapper import MotorMapper
    from elrobot_ik.config import Settings
    from elrobot_ik.service import ArmService
    from tests.helpers import FAST
    from tests.sim import SimStation

    st = SimStation()
    svc = ArmService(st, model, solver, MotorMapper(model.joint_limits), Settings(**FAST))
    bus = st.buses()[0]
    to_steps = lambda q: [svc.mapper.angle_to_steps(k, a, bus.motor(k + 1)) for k, a in enumerate(q)]  # noqa: E731
    for i, v in enumerate(to_steps(UP + [0.0]), start=1):
        s = st.servos[i]
        s.pos = s.sp = float(v)
        s.goal = v
    st.advance(0.05)
    a = list(UP)
    a[0] += 0.6
    b = list(a)
    b[1] -= 0.25
    b[3] += 0.2
    ga, gb = to_steps(a), to_steps(b)
    first = await svc.drive_joints("F1", a, speed=450, accel=10, wait=False)
    j1_0 = st.servos[1].pos
    while (st.servos[1].pos - j1_0) / (ga[0] - j1_0) < 0.85:
        st.advance(0.02)
    second = await svc.drive_joints("F1", b, speed=450, accel=10, wait=False, after_ticket=first["ticket"])
    assert second["accels"] == [10] * 7  # never a lower accel on a joint that is still moving
    assert second["speeds"][0] >= 20  # J1's leftover gets a real speed
    t0, arrived = st.now, {}
    sign = 1 if ga[0] > j1_0 else -1
    j1_max = -1e9
    while st.now - t0 < 4.0:
        st.advance(0.01)
        j1_max = max(j1_max, sign * st.servos[1].sp)
        for i in range(1, 8):
            if i not in arrived and abs(st.servos[i].pos - gb[i - 1]) <= 3:
                arrived[i] = st.now - t0
    moving = [i for i in range(1, 8) if abs(gb[i - 1] - ga[i - 1]) > 5]  # the joints segment 2 moves
    assert set(arrived) == set(range(1, 8)), arrived  # every joint got there
    assert j1_max <= sign * gb[0] + 2  # J1 never ran past its goal
    assert max(arrived[i] for i in moving) - min(arrived[i] for i in moving) < 0.25  # segment 2's joints together
    assert arrived[1] <= max(arrived[i] for i in moving) + 0.05  # J1's leftover did not crawl behind them


def test_goals_route(model, solver):
    svc, station = make_service(model, solver, frame())
    station.set_frame(at(svc, READY))
    http = TestClient(create_app(service=svc, settings=svc.settings))
    r = http.post("/api/v1/arms/F1/goals", json={"joints_rad": UP, "speed": 450, "accel": 10})
    assert r.status_code == 200, r.text
    assert r.json()["motion"]["status"] == "sent"
    r = http.post("/api/v1/arms/F1/goals", json={"joints_rad": [0, 0, 0]})
    assert r.status_code == 422


async def test_goals_stop_when_torque_does_not_come_on(model, solver):
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    client.set_frame(frame(positions=client.buses()[0].steps(), torque=False))  # stays limp after torque-on
    out = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False)
    assert out["motion"]["status"] == "stalled"
    assert addresses(client)[-1] != R.ADDR_GOAL_POSITION or len(goal_steps(client.st3215_commands[-1:])) == 0
    assert [a for a in addresses(client)].count(R.ADDR_GOAL_POSITION) == 1  # only goal := present, no target


async def test_goals_with_a_gripper_opening_move_the_jaws_with_the_arm(model, solver):
    """Operator: the jaws open on the way down to hover, as one movement. Without `gripper`, motor 8 is never written."""
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    out = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False, gripper=1.0)
    goals = goal_steps(client.st3215_commands)
    assert sorted(goals) == [1, 2, 3, 4, 5, 6, 7, 8] and len(out["goal_steps"]) == 8
    assert R.ADDR_TORQUE_LIMIT in addresses(client)  # the gripper's torque cap, as on every gripper move
    with pytest.raises(ServiceError) as e:
        await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False, gripper=1.5)
    assert e.value.code == "invalid_gripper"


async def test_goals_without_sync_give_every_joint_the_lead_speed(model, solver):
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    out = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False, sync=False)
    assert out["speeds"] == [450] * 7 and out["accels"] == [10] * 7
