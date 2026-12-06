"""Simulated ST3215 servos and station for executor tests (virtual time, no network, no hardware).

SimServo: online trapezoid setpoint generator (the model in elrobot_ik.motion_profile: Acc register in
ACCEL_UNIT_STEPS_S2 per LSB, Goal Speed in steps/s, 0 = unlimited), an optional speed quantum, a P-only
position loop approximated by a first-order lag plus a constant load sag, torque enable (writing a goal
switches torque on, as measured on the arm 2026-12-06), and fault injection hooks.

SimStation: a duck-typed StationClient. It applies sync_writes to the servos' registers, samples every servo
every `poll_s` (50 Hz like the real station) with a per-motor monotonic stamp, and publishes InferenceState
frames. The service under test gets the station's virtual clock and sleep (`attach`), so a 2 s move runs
in milliseconds of wall time and every test is deterministic.
"""
from __future__ import annotations

import asyncio
import math
from collections.abc import Callable

from elrobot_ik.motion_profile import accel_steps_s2, speed_steps_s
from elrobot_ik.station import registers as R
from elrobot_ik.station.arms import parse_frame
from elrobot_ik.station.proto import st3215_pb2
from tests.helpers import CAL_MIN, CAL_MAX, make_snapshot

SUBSTEP_S = 0.001


class SimServo:
    def __init__(self, motor_id: int, position: float, *, torque: bool = True, goal: int | None = None,
                 sag: float = 0.0, lag_tau_s: float = 0.0, speed_quantum: int = 1):
        self.id = motor_id
        self.pos = float(position)
        self.sp = float(position)  # internal setpoint
        self.v = 0.0
        self.goal = int(position if goal is None else goal)
        self.speed_reg = 0
        self.accel_reg = 0
        self.torque = torque
        self.torque_limit = 500
        self.sag = sag  # steady-state error (steps) the P-only loop leaves under load
        self.lag_tau_s = lag_tau_s
        self.speed_quantum = speed_quantum
        self.voltage_v = 12.4
        self.temperature_c = 32
        self.status = 0
        self.block: tuple[float, float] | None = None  # (lo, hi): the joint cannot leave this interval
        self.fall_speed = 0.0  # steps/s drift while limp (gravity), signed
        self.trace: list[tuple[float, float, float]] = []  # (t, setpoint, position)

    # -- registers -------------------------------------------------------------------------------------
    def write(self, address: int, value: bytes) -> None:
        if address == R.ADDR_TORQUE_ENABLE:
            on = value[0] != 0
            if on and not self.torque:
                self._energize()
            self.torque = on
        elif address == R.ADDR_GOAL_POSITION:
            self.goal = int.from_bytes(value, "little")
            if not self.torque:  # measured: a goal write switches torque on
                self._energize()
                self.torque = True
        elif address == R.ADDR_GOAL_SPEED:
            self.speed_reg = int.from_bytes(value, "little")
        elif address == R.ADDR_ACCEL:
            self.accel_reg = value[0]
        elif address == R.ADDR_TORQUE_LIMIT:
            self.torque_limit = int.from_bytes(value, "little")

    def _energize(self) -> None:
        # the setpoint starts where the joint is and runs to the goal register (a stale goal = a jump)
        self.sp = self.pos + self.sag * self._sag_sign()
        self.v = 0.0

    def _sag_sign(self) -> float:
        return 1.0

    # -- dynamics --------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        if not self.torque:
            self.pos += self.fall_speed * dt
            self.v = 0.0
        else:
            vmax = speed_steps_s(self.speed_reg)
            if self.speed_quantum > 1:
                vmax = max(self.speed_quantum, round(vmax / self.speed_quantum) * self.speed_quantum)
            a = accel_steps_s2(self.accel_reg)
            d = self.goal - self.sp
            # speed that still stops at the goal, capped at vmax; move v toward it by at most a*dt
            v_target = math.copysign(min(vmax, math.sqrt(2 * a * abs(d))), d) if d else 0.0
            dv = max(-a * dt, min(a * dt, v_target - self.v))
            self.v += dv
            step = self.v * dt
            # Snap onto the goal only when the setpoint can actually stop there (speed within what one step
            # of deceleration or ~1 step of travel removes). Faster, it overshoots and comes back: a goal
            # change can never stop a moving joint quicker than its acceleration register allows.
            can_stop = abs(self.v) <= max(2 * a * dt, math.sqrt(2 * a))
            if (can_stop and abs(step) >= abs(d)) or (abs(d) < 0.5 and abs(self.v) < 2 * a * dt):
                self.sp, self.v = float(self.goal), 0.0
            else:
                self.sp += step
            target = self.sp - self.sag * self._sag_sign()
            if self.lag_tau_s > 0:
                self.pos += (target - self.pos) * min(1.0, dt / self.lag_tau_s)
            else:
                self.pos = target
        if self.block is not None:
            self.pos = min(max(self.pos, self.block[0]), self.block[1])

    def snapshot(self) -> bytes:
        return make_snapshot(int(round(self.pos)) % 4096, voltage_v=self.voltage_v, torque=self.torque, status=self.status,
                             goal=self.goal, speed=self.speed_reg, accel=self.accel_reg, temperature_c=self.temperature_c,
                             present_speed=int(round(self.v)) if self.torque else 0)


class SimStation:
    """Duck-typed StationClient over simulated servos, on a virtual clock."""

    def __init__(self, positions: list[int] | None = None, *, serial: str = "F1", poll_s: float = 0.02,
                 torque: bool = True, goals: list[int] | None = None, **servo_kw):
        positions = positions or [2048] * 8
        self.serial = serial
        self.now = 0.0
        self.poll_s = poll_s
        self.connected = True
        self.servos = {i: SimServo(i, positions[i - 1], torque=torque, goal=None if goals is None else goals[i - 1], **servo_kw)
                       for i in range(1, 9)}
        self.sent: list[list] = []
        self.sent_at: list[float] = []
        self.on_send: Callable[[list], None] | None = None
        self.publishing = True  # False: the station stops publishing frames (frame gap)
        self.missing: set[int] = set()  # motors absent from the frames (disconnected)
        self.read_errors: set[int] = set()  # motors whose reads fail (error field, empty state)
        self.frozen_samples: set[int] = set()  # motors whose sample is not refreshed (same stamp)
        self.outliers: dict[int, list[dict]] = {}  # motor -> queued one-sample register overrides
        self.faults: list[tuple[float, Callable[[SimStation], None]]] = []  # (at time, action)
        self._samples: dict[int, tuple[int, bytes, bool]] = {}  # motor -> (stamp_ns, state, error)
        self._next_poll = 0.0
        self.latest_frame: bytes | None = None
        self.latest_frame_at: float | None = None
        self._poll()

    # -- clock -----------------------------------------------------------------------------------------
    def clock(self) -> float:
        return self.now

    async def sleep(self, dt: float) -> None:
        self.advance(dt)
        await asyncio.sleep(0)

    def advance(self, dt: float) -> None:
        end = self.now + dt
        while self.now < end - 1e-12:
            h = min(SUBSTEP_S, end - self.now)
            for s in self.servos.values():
                s.step(h)
            self.now += h
            for s in self.servos.values():
                s.trace.append((self.now, s.sp, s.pos))
            due = [f for f in self.faults if f[0] <= self.now]
            for f in due:
                self.faults.remove(f)
                f[1](self)
            if self.now >= self._next_poll - 1e-12:
                self._poll()

    def at(self, t: float, action: Callable[[SimStation], None]) -> None:
        """Run `action(station)` once the virtual clock reaches t (relative to now)."""
        self.faults.append((self.now + t, action))

    def _poll(self) -> None:
        self._next_poll = self.now + self.poll_s
        for i, s in self.servos.items():
            if i in self.frozen_samples and i in self._samples:
                continue
            if i in self.read_errors:
                self._samples[i] = (int(self.now * 1e9), b"", True)
                continue
            snap = s.snapshot()
            if self.outliers.get(i):
                over = self.outliers[i].pop(0)
                buf = bytearray(snap)
                for addr, value in over.items():
                    buf[addr] = value
                snap = bytes(buf)
            self._samples[i] = (int(self.now * 1e9), snap, False)
        if self.publishing:
            self.latest_frame = self._frame()
            self.latest_frame_at = self.now

    def _frame(self) -> bytes:
        state = st3215_pb2.InferenceState()
        b = state.buses.add()
        b.bus.serial_number = self.serial
        for i in sorted(self._samples):
            if i in self.missing:
                continue
            stamp, snap, err = self._samples[i]
            m = b.motors.add()
            m.id = i
            m.monotonic_stamp_ns = stamp
            m.state = snap
            m.range_min, m.range_max, m.range_freezed = CAL_MIN, CAL_MAX, True
            if err:
                m.error.kind = st3215_pb2.ST3215Error.SEK_TIMEOUT
                m.error.description = "no response"
        return state.SerializeToString()

    # -- StationClient surface -------------------------------------------------------------------------
    def frame_age_ms(self):
        return None if self.latest_frame_at is None else (self.now - self.latest_frame_at) * 1000.0

    def buses(self):
        return [] if self.latest_frame is None else parse_frame(self.latest_frame)

    async def send_commands(self, commands):
        cmds = list(commands)
        self.sent.append(cmds)
        self.sent_at.append(self.now)
        for c in cmds:
            if isinstance(c, st3215_pb2.Command) and c.target_bus_serial == self.serial:
                for w in c.sync_write.motors:
                    if w.motor_id in self.servos:
                        self.servos[w.motor_id].write(c.sync_write.address, w.value)
        if self.on_send:
            self.on_send(cmds)
        await asyncio.sleep(0)

    @property
    def st3215_commands(self) -> list[st3215_pb2.Command]:
        return [c for b in self.sent for c in b if isinstance(c, st3215_pb2.Command)]

    def attach(self, svc) -> None:
        """Run the service on this station's virtual clock."""
        svc._clock = self.clock
        svc._sleep = self.sleep


def run_to_rest(station: SimStation, timeout_s: float = 10.0) -> None:
    """Advance until every servo's setpoint has reached its goal (or timeout)."""
    t0 = station.now
    while station.now - t0 < timeout_s:
        station.advance(0.01)
        if all(abs(s.sp - s.goal) < 1e-6 and s.v == 0 for s in station.servos.values()):
            return
