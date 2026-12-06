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


def speed_command(bus_serial: str, motor_ids: Sequence[int], speed: int) -> st3215_pb2.Command:
    if not 0 <= speed <= 0xFFFF:
        raise ValueError(f"speed out of range: {speed}")
    return sync_write(bus_serial, R.ADDR_GOAL_SPEED, [(m, speed.to_bytes(2, "little")) for m in motor_ids])


def speed_map_command(bus_serial: str, speeds: dict[int, int]) -> st3215_pb2.Command:
    """A goal speed per motor (one sync write): scaled by each joint's distance, all joints arrive together."""
    for m, v in speeds.items():
        if not 0 <= v <= 0xFFFF:
            raise ValueError(f"speed out of range for motor {m}: {v}")
    return sync_write(bus_serial, R.ADDR_GOAL_SPEED, [(m, int(v).to_bytes(2, "little")) for m, v in speeds.items()])


def accel_map_command(bus_serial: str, accels: dict[int, int]) -> st3215_pb2.Command:
    for m, v in accels.items():
        if not 0 <= v <= 0xFF:
            raise ValueError(f"accel out of range for motor {m}: {v}")
    return sync_write(bus_serial, R.ADDR_ACCEL, [(m, bytes([int(v)])) for m, v in accels.items()])


def accel_command(bus_serial: str, motor_ids: Sequence[int], accel: int) -> st3215_pb2.Command:
    if not 0 <= accel <= 0xFF:
        raise ValueError(f"accel out of range: {accel}")
    return sync_write(bus_serial, R.ADDR_ACCEL, [(m, bytes([accel])) for m in motor_ids])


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


def speeds_command(bus_serial: str, speeds: dict[int, int]) -> st3215_pb2.Command:
    """Per-motor Goal Speed (steps/s). 0 means 'unlimited' on the servo, so it is refused here."""
    for motor_id, v in speeds.items():
        if not 1 <= v <= 0x7FFF:
            raise ValueError(f"speed for motor {motor_id} out of range: {v}")
    return sync_write(bus_serial, R.ADDR_GOAL_SPEED, [(m, v.to_bytes(2, "little")) for m, v in speeds.items()])


def accels_command(bus_serial: str, accels: dict[int, int]) -> st3215_pb2.Command:
    """Per-motor Acc (R.ACCEL_UNIT_STEPS_S2 per LSB). 0 means 'no ramp' on the servo, so it is refused here."""
    for motor_id, a in accels.items():
        if not 1 <= a <= 254:
            raise ValueError(f"accel for motor {motor_id} out of range: {a}")
    return sync_write(bus_serial, R.ADDR_ACCEL, [(m, bytes([a])) for m, a in accels.items()])


def synced_drive_commands(bus_serial: str, goals: dict[int, int], speeds: dict[int, int], accels: dict[int, int],
                          hold_at: dict[int, int]) -> list[list[st3215_pb2.Command]]:
    """The writes that start a synchronized move, as packs to send one after another:

    1. `hold_at` (motor -> its present position) for motors whose torque is off: their goal register may
       be stale (after a Freeze every goal read 0; once ~1600 steps off on J3), and writing a goal switches
       torque on (measured 2026-12-06), so the goal := present write itself energizes them in place.
       Empty when every motor already holds.
    2. torque on, then each motor's own speed and acceleration (see motion_profile.plan_sync).
    3. the new goals, which start the move once 1. and 2. are in place.

    No torque-on is ever sent while a goal register may be stale, and a lost 3. leaves the arm holding.
    """
    ids = list(goals)
    missing = [i for i in ids if i not in speeds or i not in accels]
    if missing:
        raise ValueError(f"no speed/accel for motors {missing}")
    hold = [goal_command(bus_serial, hold_at)] if hold_at else []
    setup = [torque_command(bus_serial, ids, True),
             speeds_command(bus_serial, {i: speeds[i] for i in ids}),
             accels_command(bus_serial, {i: accels[i] for i in ids})]
    return [hold, setup, [goal_command(bus_serial, goals)]]


def drive_commands(bus_serial: str, goals: dict[int, int], speed: int, accel: int) -> list[st3215_pb2.Command]:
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
