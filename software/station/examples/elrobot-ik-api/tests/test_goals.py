"""POST /arms/{id}/goals: synchronized joint goals without waiting (blending), on a fake station."""
import pytest
from fastapi.testclient import TestClient

from elrobot_ik.api.app import create_app
from elrobot_ik.service import ServiceError
from elrobot_ik.station import registers as R
from tests.helpers import goal_steps, make_elrobot_bus, make_frame, make_service

READY = [0.0, 0.48, -0.12, -0.05, 0.0, 1.26, 0.0]  # gripper down, clear of the table
UP = [0.1, 0.40, -0.10, -0.05, 0.0, 1.20, 0.1]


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
    assert all(1 <= v <= 450 for v in out["speeds"]) and out["duration_s"] > 0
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


async def test_blended_goals_start_from_the_goal_registers(model, solver):
    """The second goal is planned from where the servos are heading (the first goal), not where they are."""
    svc, client = make_service(model, solver, frame())
    client.set_frame(at(svc, READY))
    first = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False)  # the fake arm does not move
    client.sent.clear()
    second = await svc.drive_joints("F1", UP, speed=450, accel=10, wait=False)  # same goal again: nothing to travel
    assert second["goal_steps"] == first["goal_steps"] and second["duration_s"] == 0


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
