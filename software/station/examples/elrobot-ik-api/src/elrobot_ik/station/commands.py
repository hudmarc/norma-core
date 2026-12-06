"""Build ST3215 sync-write commands and wrap them for the station command queue."""
from __future__ import annotations

from collections.abc import Sequence

from elrobot_ik.station import registers as R
from elrobot_ik.station.proto import commands_pb2, drivers_pb2, mirroring_pb2, st3215_pb2


def sync_write(bus_serial: str, address: int, writes: list[tuple[int, bytes]]) -> st3215_pb2.Command:
    cmd = st3215_pb2.Command(target_bus_serial=bus_serial)
    cmd.sync_write.address = address
    for motor_id, value in writes:
        w = cmd.sync_write.motors.add()
        w.motor_id = motor_id
        w.value = value
    return cmd


def torque_command(bus_serial: str, motor_ids: Sequence[int], enabled: bool) -> st3215_pb2.Command:
    return sync_write(bus_serial, R.ADDR_TORQUE_ENABLE, [(m, b"\x01" if enabled else b"\x00") for m in motor_ids])


def _per_motor(motor_ids: Sequence[int], value: int | dict[int, int]) -> dict[int, int]:
    return {m: int(value[m] if isinstance(value, dict) else value) for m in motor_ids}


def speed_command(bus_serial: str, motor_ids: Sequence[int], speed: int | dict[int, int]) -> st3215_pb2.Command:
    """Goal speed (steps/s), one for all or per motor id. 0 means the servo's maximum."""
    v = _per_motor(motor_ids, speed)
    if any(not 0 <= s <= 0xFFFF for s in v.values()):
        raise ValueError(f"speed out of range: {speed}")
    return sync_write(bus_serial, R.ADDR_GOAL_SPEED, [(m, s.to_bytes(2, "little")) for m, s in v.items()])


def accel_command(bus_serial: str, motor_ids: Sequence[int], accel: int | dict[int, int]) -> st3215_pb2.Command:
    """Acceleration (units of 100 steps/s^2), one for all or per motor id. 0 means no ramp at all."""
    v = _per_motor(motor_ids, accel)
    if any(not 0 <= a <= 0xFF for a in v.values()):
        raise ValueError(f"accel out of range: {accel}")
    return sync_write(bus_serial, R.ADDR_ACCEL, [(m, bytes([a])) for m, a in v.items()])


ACCEL_UNIT = 100  # steps/s^2 per unit of the acceleration register


def synced_profile(present: dict[int, int], goals: dict[int, int], speed: int, accel: int) -> tuple[dict[int, int], dict[int, int]]:
    """Per-motor (speeds, accels) that make every motor in `goals` start and arrive together: the one
    with the longest way gets `speed` and `accel`, each other one the same fraction of both, so all
    follow the same trapezoid scaled by their distance (a straight line in joint space, ramping up
    and down together). Never 0: on an ST3215 that means full speed / no ramp."""
    dist = {m: abs(g - present[m]) if present.get(m, -1) >= 0 else 0 for m, g in goals.items()}
    longest = max(dist.values(), default=0)
    if longest == 0:
        return {m: speed for m in goals}, {m: accel for m in goals}
    return ({m: max(1, round(speed * d / longest)) for m, d in dist.items()},
            {m: max(1, round(accel * d / longest)) for m, d in dist.items()})


def move_duration_s(present: dict[int, int], goals: dict[int, int], speed: int, accel: int) -> float:
    """How long the longest motor takes on its trapezoid (speed steps/s, accel register units)."""
    longest = max((abs(g - present[m]) for m, g in goals.items() if present.get(m, -1) >= 0), default=0)
    a = max(accel, 1) * ACCEL_UNIT
    if longest <= speed * speed / a:  # never reaches full speed: a triangle
        return 2 * (longest / a) ** 0.5
    return longest / speed + speed / a


def torque_limit_command(bus_serial: str, motor_ids: Sequence[int], limit: int) -> st3215_pb2.Command:
    """Cap the output torque (0..1000 = 0..100 %). RAM: a power cycle restores the EEPROM maximum."""
    if not 0 <= limit <= 1000:
        raise ValueError(f"torque limit out of range: {limit}")
    return sync_write(bus_serial, R.ADDR_TORQUE_LIMIT, [(m, limit.to_bytes(2, "little")) for m in motor_ids])


def goal_command(bus_serial: str, steps_by_id: dict[int, int]) -> st3215_pb2.Command:
    writes: list[tuple[int, bytes]] = []
    for motor_id, steps in steps_by_id.items():
        if not 0 <= steps <= R.MAX_STEP:
            raise ValueError(f"goal for motor {motor_id} out of range: {steps}")
        writes.append((motor_id, steps.to_bytes(2, "little")))
    return sync_write(bus_serial, R.ADDR_GOAL_POSITION, writes)


def mirroring_stop_command(bus_serial: str) -> commands_pb2.DriverCommand:
    """Release a bus from the station's leader->follower mirroring, so our goals are not overridden."""
    cmd = mirroring_pb2.Command(type=mirroring_pb2.CT_STOP_MIRROR)
    cmd.source.type = mirroring_pb2.MBT_ST3215
    cmd.source.unique_id = bus_serial
    return commands_pb2.DriverCommand(type=drivers_pb2.STC_MOTOR_MIRRORING_COMMAND, body=cmd.SerializeToString())


def pack_commands(commands: Sequence[st3215_pb2.Command | commands_pb2.DriverCommand]) -> bytes:
    """Wrap st3215 commands (and ready-made driver commands) in one StationCommandsPack."""
    pack = commands_pb2.StationCommandsPack()
    for c in commands:
        if isinstance(c, commands_pb2.DriverCommand):
            pack.commands.append(c)
            continue
        d = pack.commands.add()
        d.type = drivers_pb2.STC_ST3215_COMMAND
        d.body = c.SerializeToString()
    return pack.SerializeToString()


def drive_commands(bus_serial: str, goals: dict[int, int], speed: int | dict[int, int],
                   accel: int | dict[int, int]) -> list[st3215_pb2.Command]:
    """The servo writes that start a move: torque on, speed, acceleration (one pack), then the goals.

    Returns [setup_pack..., goal]; callers send the first three as one write and the goal as the
    next (speed and accel must be in place before the goal triggers movement).
    """
    ids = list(goals)
    return [
        torque_command(bus_serial, ids, True),
        speed_command(bus_serial, ids, speed),
        accel_command(bus_serial, ids, accel),
        goal_command(bus_serial, goals),
    ]
