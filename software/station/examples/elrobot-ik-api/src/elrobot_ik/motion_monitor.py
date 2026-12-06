"""Execution monitor: per-motor samples decoded from station frames, and the stop rules checked while a move runs.

Pure (no I/O): the service feeds it every poll's frame and its own clock, and acts on the Fault it returns.

Samples. The station reads each servo at 50 Hz and republishes the whole InferenceState after every read, so
the same motor sample appears in many frames. A sample is DISTINCT when its per-motor `monotonic_stamp_ns`
changed (with no stamp, every poll counts as distinct). A failed read is stored by the station as that
motor's state with EMPTY data and the `error` field set: it decodes as position 0, 0 V, torque off, so it
is never taken for real values; it counts as a failed read instead.

Rules (thresholds in Settings; every rule except comms must hold on `debounce_samples` consecutive distinct
samples of the motor, because the far servos report isolated 0x3E/0x3F outliers in 0.3-1 % of samples):
  comms_lost      no new sample of a motor for > comms_timeout_ms (status unknown)
  read_failed     `max_failed_reads` (3) consecutive failed reads of a motor (status unknown)
  motor_missing   a motor seen at the start is gone from the bus (the station drops it after 100 ms of
                  failed reads) (status unknown)
  voltage_low     < min_voltage_v at any servo (status stalled)
  overheat        > max_temperature_c at any servo (stalled)
  status          a fault bit in the status register: every protection bit; the voltage bit only when the
                  measured voltage is outside registers.VOLTAGE_BIT_BENIGN_V (on this supply the restored
                  12.0 V EEPROM limit sets it permanently; the real low-voltage stop is voltage_low) (stalled)
  torque_lost     torque reads off on a motor that should hold (torque on at the start, or commanded) (stalled)
  tracking        an arm joint (not the gripper: closing on objects is its job) further than track_error_deg
                  from its expected position on the synchronized profile, for > track_error_s (stalled)
  readback        the goal register read back differs from what was written, on samples first seen more than
                  readback_grace_s after the write (stalled). Speed and accel are only logged when they differ:
                  some firmware clamps accel (port.rs) and the speed register's storage is unverified.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from elrobot_ik.motion_profile import AxisProfile
from elrobot_ik.station import registers as R
from elrobot_ik.station.proto import st3215_pb2

log = logging.getLogger(__name__)

ARM_JOINTS = frozenset(range(1, 8))
UNKNOWN_KINDS = frozenset({"comms_lost", "read_failed", "motor_missing", "station_disconnected", "bus_lost"})


@dataclass(frozen=True)
class Sample:
    id: int
    stamp_ns: int
    valid: bool  # a complete register snapshot and no station-reported read error
    steps: int = -1
    goal: int = -1
    speed_reg: int = 0
    accel_reg: int = 0
    torque: bool = False
    present_speed: int = 0  # steps/s, signed (the servo reports it in coarse steps)
    voltage_v: float = 0.0
    temperature_c: int = 0
    fault_bits: int = 0  # status bits that are faults (registers.blocking_status)
    flags: tuple[str, ...] = ()
    error: str = ""


def parse_samples(frame: bytes | None, serial: str) -> dict[int, Sample] | None:
    """motor id -> Sample for the bus `serial`; None when there is no frame or the bus is not in it."""
    if frame is None:
        return None
    state = st3215_pb2.InferenceState.FromString(frame)
    bus = next((b for b in state.buses if b.bus.serial_number == serial), None)
    if bus is None:
        return None
    out: dict[int, Sample] = {}
    for m in bus.motors:
        data = bytes(m.state)
        if m.HasField("error") or not R.complete(data):
            kind = st3215_pb2.ST3215Error.ST3215ErrorKind.Name(m.error.kind) if m.HasField("error") else "truncated snapshot"
            out[m.id] = Sample(m.id, m.monotonic_stamp_ns, False, error=f"{kind}: {m.error.description}".rstrip(": "))
            continue
        out[m.id] = Sample(
            m.id, m.monotonic_stamp_ns, True, steps=R.present_position(data), goal=R.goal_position(data),
            speed_reg=R.goal_speed(data), accel_reg=R.accel(data), torque=R.torque_enabled(data),
            present_speed=R.present_speed(data), voltage_v=R.voltage_v(data), temperature_c=R.temperature_c(data), fault_bits=R.blocking_status(data),
            flags=tuple(R.status_flags(data)))
    return out


@dataclass(frozen=True)
class Fault:
    kind: str
    motors: tuple[int, ...]
    detail: str

    @property
    def status(self) -> str:
        """The MotionResult status: data lost = unknown; a physical fault the service stopped = stalled."""
        return "unknown" if self.kind in UNKNOWN_KINDS else "stalled"

    @property
    def reason(self) -> str:
        return f"{self.kind}: {self.detail}"


@dataclass
class _Track:
    last_stamp: int | None = None
    new_at: float = 0.0  # our clock, when the last distinct sample arrived
    valid: Sample | None = None  # newest valid sample
    valid_at: float = 0.0
    failed_reads: int = 0
    streak: dict[str, int] = field(default_factory=dict)  # rule -> consecutive distinct samples violating it
    since: dict[str, float] = field(default_factory=dict)  # rule -> our time of the first violating sample


class MotionMonitor:
    """Stop rules for one motion. `start_attempt` before each goal write; `observe` every poll."""

    def __init__(self, settings, *, motors: list[int], holding: set[int], now: float):
        self.s = settings
        self.motors = list(motors)  # every motor of the arm at the start
        self.holding = set(holding)  # motors that must keep torque
        self.tracks: dict[int, _Track] = {i: _Track(new_at=now) for i in self.motors}
        self.commanded: dict[int, int] = {}
        self.speeds: dict[int, int] = {}
        self.accels: dict[int, int] = {}
        self.profiles: dict[int, AxisProfile] = {}
        self.t_write = now
        self._accel_logged: set[int] = set()

    # -- attempt ---------------------------------------------------------------------------------------
    def start_attempt(self, commanded: dict[int, int], profiles: dict[int, AxisProfile], speeds: dict[int, int],
                      accels: dict[int, int], now: float) -> None:
        self.commanded = dict(commanded)
        self.profiles = dict(profiles)
        self.speeds = dict(speeds)
        self.accels = dict(accels)
        self.t_write = now
        for tr in self.tracks.values():
            tr.streak.pop("tracking", None)
            tr.since.pop("tracking", None)
            tr.streak.pop("readback", None)

    # -- views -----------------------------------------------------------------------------------------
    def positions(self, ids) -> list[int]:
        """Newest valid position per motor id (-1 when none was seen)."""
        return [(tr.valid.steps if (tr := self.tracks.get(i)) and tr.valid else -1) for i in ids]

    def fresh_position(self, i: int, now: float) -> int | None:
        tr = self.tracks.get(i)
        if tr is None or tr.valid is None or now - tr.valid_at > self.s.comms_timeout_ms / 1000:
            return None
        return tr.valid.steps

    def planned_duration(self) -> float:
        return max((p.duration for p in self.profiles.values()), default=0.0)

    def expected(self, i: int, now: float) -> float | None:
        p = self.profiles.get(i)
        return None if p is None else p.position(now - self.t_write)

    # -- rules -----------------------------------------------------------------------------------------
    def observe(self, now: float, samples: dict[int, Sample]) -> Fault | None:
        missing = [i for i in self.motors if i not in samples]
        if missing:
            return Fault("motor_missing", tuple(missing), f"motors {missing} gone from the bus")
        for i in self.motors:
            fault = self._observe_motor(i, samples[i], now)
            if fault:
                return fault
        return None

    def _observe_motor(self, i: int, smp: Sample, now: float) -> Fault | None:
        tr = self.tracks[i]
        distinct = smp.stamp_ns == 0 or smp.stamp_ns != tr.last_stamp
        if not distinct:
            gap_ms = (now - tr.new_at) * 1000
            if gap_ms > self.s.comms_timeout_ms:
                return Fault("comms_lost", (i,), f"no new sample of motor {i} for {gap_ms:.0f} ms")
            return None
        tr.last_stamp, tr.new_at = smp.stamp_ns, now
        if not smp.valid:
            tr.failed_reads += 1
            if tr.failed_reads >= self.s.max_failed_reads:
                return Fault("read_failed", (i,), f"motor {i}: {tr.failed_reads} consecutive failed reads ({smp.error})")
            return None
        tr.failed_reads = 0
        tr.valid, tr.valid_at = smp, now
        for rule, bad, detail in self._rules(i, smp, now):
            if not bad:
                tr.streak.pop(rule, None)
                tr.since.pop(rule, None)
                continue
            tr.streak[rule] = tr.streak.get(rule, 0) + 1
            tr.since.setdefault(rule, now)
            held_s = now - tr.since[rule]
            if tr.streak[rule] >= self.s.debounce_samples and (rule != "tracking" or held_s > self.s.track_error_s):
                return Fault(rule, (i,), detail)
        return None

    def _rules(self, i: int, smp: Sample, now: float):
        s = self.s
        yield ("voltage_low", smp.voltage_v < s.min_voltage_v,
               f"motor {i} at {smp.voltage_v:.1f} V (< {s.min_voltage_v} V)")
        yield ("overheat", smp.temperature_c > s.max_temperature_c,
               f"motor {i} at {smp.temperature_c} C (> {s.max_temperature_c} C)")
        yield ("status", smp.fault_bits != 0, f"motor {i} status 0x{smp.fault_bits:02x} ({', '.join(smp.flags)})")
        yield ("torque_lost", i in self.holding and not smp.torque, f"motor {i} torque off while it should hold")
        if i in self.commanded:
            yield ("tracking", *self._tracking(i, smp, now))
            yield ("readback", *self._readback(i, smp, now))

    def _tracking(self, i: int, smp: Sample, now: float) -> tuple[bool, str]:
        prof = self.profiles.get(i)
        if i not in ARM_JOINTS or prof is None or not math.isfinite(self.s.track_error_deg):
            return False, ""
        t = now - self.t_write
        a, b = prof.position(max(0.0, t - self.s.track_lag_allow_s)), prof.position(t)
        lo, hi = min(a, b), max(a, b)
        err = lo - smp.steps if smp.steps < lo else (smp.steps - hi if smp.steps > hi else 0.0)
        limit = self.s.track_error_deg * R.STEPS_PER_REV / 360.0
        return abs(err) > limit, f"motor {i} {abs(err):.0f} steps ({abs(err) * 360 / R.STEPS_PER_REV:.1f} deg) " \
                                 f"off its profile (at {smp.steps}, expected {lo:.0f}..{hi:.0f})"

    def _readback(self, i: int, smp: Sample, now: float) -> tuple[bool, str]:
        if now - self.t_write < self.s.readback_grace_s:
            return False, ""
        want_goal = self.commanded[i]
        want_speed, want_accel = self.speeds.get(i), self.accels.get(i)
        if ((want_accel is not None and smp.accel_reg != want_accel) or (want_speed is not None and smp.speed_reg != want_speed)) \
                and i not in self._accel_logged:
            self._accel_logged.add(i)
            log.warning("motor %d reads speed %d accel %d, written %s / %s (not a stop: firmware may store them "
                        "differently; the tracking rule catches a motor that does not follow)",
                        i, smp.speed_reg, smp.accel_reg, want_speed, want_accel)
        bad_goal = abs(smp.goal - want_goal) > self.s.readback_tolerance_steps
        return bad_goal, f"motor {i} reads goal {smp.goal}, written goal {want_goal}"
