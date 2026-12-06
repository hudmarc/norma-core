"""Servo motion model and synchronized per-motor goal speed / acceleration (pure: no I/O).

Servo model (Feetech ST3215 position mode, as assumed here and in the test simulator; to be validated on
hardware): after a goal write the servo's internal setpoint runs a trapezoid from where it is to the goal,
accelerating at the Acc register (0x29, ACCEL_UNIT_STEPS_S2 per LSB) up to the Goal Speed register (0x2E,
steps/s), and decelerating at the same rate into the goal. The P-only position loop then tracks that
setpoint with a load-dependent lag and a steady-state sag. 0 in either register means "no limit" (fastest
the servo can do), so a computed register value must never round to 0.

Before this module every commanded motor got the SAME speed and accel: each joint ran its own trapezoid,
the short moves finished first, and the executed path bent away from the straight joint-space line that the
collision check validates. `plan_sync` gives each motor its own speed and accel so that all of them run the
same normalised profile and arrive together; `executed_path` returns the time-sampled path the servos follow
for any register values, so a swept check can validate exactly what will be executed.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from elrobot_ik.station.registers import ACCEL_UNIT_STEPS_S2, STEPS_PER_REV

ACCEL_REG_MAX = 254  # u8 register; 255 is avoided like the driver does (DEFAULT_ACCEL = 254)
SPEED_REG_MAX = 0x7FFF
SERVO_MAX_SPEED = 3400.0  # steps/s, what a 0 speed register means (ST3215 at 12 V, ~50 rpm)
SERVO_MAX_ACCEL = ACCEL_REG_MAX * ACCEL_UNIT_STEPS_S2  # what a 0 accel register is taken to mean
STEPS_PER_RAD = STEPS_PER_REV / (2 * math.pi)


def speed_steps_s(speed_reg: int) -> float:
    return SERVO_MAX_SPEED if speed_reg <= 0 else float(speed_reg)


def accel_steps_s2(accel_reg: int) -> float:
    return float(SERVO_MAX_ACCEL) if accel_reg <= 0 else float(accel_reg * ACCEL_UNIT_STEPS_S2)


def trapezoid_duration(distance: float, v: float, a: float) -> float:
    """Time to travel `distance` from rest to rest with peak speed `v` and acceleration `a`."""
    d = abs(distance)
    if d == 0:
        return 0.0
    if d <= v * v / a:  # never reaches v: triangular
        return 2.0 * math.sqrt(d / a)
    return d / v + v / a


@dataclass(frozen=True)
class AxisProfile:
    """One servo's setpoint from p0 (at rest) to p1: trapezoid with peak speed v and acceleration a."""
    p0: float
    p1: float
    v: float  # steps/s, > 0
    a: float  # steps/s^2, > 0

    @property
    def distance(self) -> float:
        return abs(self.p1 - self.p0)

    @property
    def v_peak(self) -> float:
        return min(self.v, math.sqrt(self.distance * self.a))

    @property
    def t_acc(self) -> float:
        return self.v_peak / self.a

    @property
    def duration(self) -> float:
        return trapezoid_duration(self.distance, self.v, self.a)

    def travelled(self, t: float) -> float:
        """Distance covered after t seconds (0..distance)."""
        d, T = self.distance, self.duration
        if d == 0 or t >= T:
            return d
        if t <= 0:
            return 0.0
        vp, ta = self.v_peak, self.t_acc
        if t < ta:
            return 0.5 * self.a * t * t
        if t <= T - ta:
            return 0.5 * vp * ta + vp * (t - ta)
        r = T - t
        return d - 0.5 * self.a * r * r

    def position(self, t: float) -> float:
        return self.p0 + math.copysign(self.travelled(t), self.p1 - self.p0)

    def velocity(self, t: float) -> float:
        d, T = self.distance, self.duration
        if d == 0 or t <= 0 or t >= T:
            return 0.0
        vp, ta = self.v_peak, self.t_acc
        mag = self.a * t if t < ta else (vp if t <= T - ta else self.a * (T - t))
        return math.copysign(mag, self.p1 - self.p0)


@dataclass(frozen=True)
class SyncPlan:
    """Per-motor register values for one move and the setpoint profiles they produce."""
    speeds: dict[int, int]  # Goal Speed register per motor (steps/s, >= 1)
    accels: dict[int, int]  # Acc register per motor (ACCEL_UNIT_STEPS_S2 per LSB, >= 1)
    profiles: dict[int, AxisProfile]

    @property
    def duration(self) -> float:
        return max((p.duration for p in self.profiles.values()), default=0.0)

    def expected(self, t: float) -> dict[int, float]:
        return {i: p.position(t) for i, p in self.profiles.items()}


def profiles_from_registers(start: Mapping[int, float], goals: Mapping[int, float], speeds: Mapping[int, int],
                            accels: Mapping[int, int]) -> dict[int, AxisProfile]:
    """The setpoint profile each servo runs for these registers, from rest at `start`."""
    return {i: AxisProfile(float(start[i]), float(goals[i]), speed_steps_s(speeds[i]), accel_steps_s2(accels[i]))
            for i in goals}


def plan_uniform(start: Mapping[int, float], goals: Mapping[int, int], speed: int, accel: int) -> SyncPlan:
    """The old behavior: one speed and accel for every motor (joints arrive at different times)."""
    speeds = {i: int(speed) for i in goals}
    accels = {i: int(accel) for i in goals}
    return SyncPlan(speeds, accels, profiles_from_registers(start, goals, speeds, accels))


def plan_sync(start: Mapping[int, float], goals: Mapping[int, int], speed: int, accel: int, *,
              min_speed: int = 1, heavy_ids: Sequence[int] = (), heavy_accel_budget: int = 0) -> SyncPlan:
    """Synchronized plan (see `_plan_sync`), optionally power-limited.

    Peak supply current comes from the heavy joints (J2-J4 lift the arm) accelerating at the same time; on
    a ~4 A adapter for all 8 servos that sags the voltage. Staggering them would bend the path, so instead,
    with `heavy_accel_budget` > 0, the whole move's acceleration is lowered until the Acc registers of
    `heavy_ids` sum to at most the budget (in Acc LSB). Every joint scales together: the path stays straight,
    only slower. The lead never drops below 1 LSB.
    """
    plan = _plan_sync(start, goals, speed, accel, min_speed=min_speed)
    if heavy_accel_budget <= 0:
        return plan
    while accel > 1 and sum(plan.accels[i] for i in heavy_ids if i in plan.accels and start[i] != goals[i]) > heavy_accel_budget:
        accel -= 1
        plan = _plan_sync(start, goals, speed, accel, min_speed=min_speed)
    return plan


def _plan_sync(start: Mapping[int, float], goals: Mapping[int, int], speed: int, accel: int, *,
               min_speed: int = 1) -> SyncPlan:
    """Per-motor speed and accel so every motor runs the same normalised trapezoid and arrives together.

    The motor with the largest move (the lead) gets `speed` and `accel` (the caller clamps those to the
    API ranges). Each other motor i needs a_i = accel * d_i / d_lead and v_i = speed * d_i / d_lead; the
    Acc register is coarse (1 LSB = ACCEL_UNIT_STEPS_S2), so a_i is rounded UP to whole LSBs (>= 1: 0 would
    mean unlimited) and v_i is then solved so the motor's own trapezoid still lasts exactly the lead's T:
    v = (a T - sqrt(a^2 T^2 - 4 a d)) / 2. Speeds below `min_speed` are raised to it (that motor then
    arrives early by at most d_i / min_speed - ...; see the tests for the resulting path deviation).
    """
    dist = {i: abs(float(goals[i]) - float(start[i])) for i in goals}
    lead = max(dist, key=lambda i: dist[i], default=None)
    if lead is None or dist[lead] == 0:
        return plan_uniform(start, goals, speed, accel)
    v_lead, a_lead = speed_steps_s(speed), accel_steps_s2(accel)
    T = trapezoid_duration(dist[lead], v_lead, a_lead)
    speeds: dict[int, int] = {}
    accels: dict[int, int] = {}
    for i, d in dist.items():
        if i == lead or d == 0:
            speeds[i], accels[i] = int(speed), int(accel)
            continue
        a_min = min(max(1, math.ceil(accel * d / dist[lead] - 1e-9)), ACCEL_REG_MAX)
        while accel_steps_s2(a_min) * T * T < 4 * d and a_min < ACCEL_REG_MAX:  # numerically infeasible
            a_min += 1
        a = accel_steps_s2(a_min)
        disc = max(0.0, a * a * T * T - 4 * a * d)
        v = (a * T - math.sqrt(disc)) / 2
        # The speed register is an integer: of its two neighbours keep the one whose trapezoid lasts closest
        # to T. (Raising the accel to match T better was tried: it bends the path more than it helps.)
        candidates = {min(max(min_speed, c), max(1, int(speed))) for c in (math.floor(v), math.ceil(v))}
        speeds[i] = min(candidates, key=lambda c: abs(trapezoid_duration(d, c, a) - T))
        accels[i] = a_min
    return SyncPlan(speeds, accels, profiles_from_registers(start, goals, speeds, accels))


# -- executed path -------------------------------------------------------------------------------------------

def executed_path_steps(start: Sequence[float], goal: Sequence[float], speeds: Sequence[int], accels: Sequence[int],
                        dt: float) -> list[tuple[float, list[float]]]:
    """(t, setpoint steps per motor) every dt seconds until the last motor arrives (both ends included)."""
    profs = [AxisProfile(float(s), float(g), speed_steps_s(v), accel_steps_s2(a))
             for s, g, v, a in zip(start, goal, speeds, accels)]
    T = max((p.duration for p in profs), default=0.0)
    n = max(1, math.ceil(T / dt - 1e-9))
    return [(min(T, k * dt), [p.position(min(T, k * dt)) for p in profs]) for k in range(n + 1)]


def executed_path(q0: Sequence[float], q1: Sequence[float], per_motor_speed: Sequence[int],
                  per_motor_accel: Sequence[int], dt: float,
                  steps_per_rad: float | Sequence[float] = STEPS_PER_RAD) -> list[tuple[float, list[float]]]:
    """The time-sampled joint path (radians) the servos follow from q0 to q1 with these register values.

    `per_motor_speed` / `per_motor_accel` are the Goal Speed / Acc register values per joint (as sent).
    `steps_per_rad` converts joint angles to servo steps (a calibrated joint's arc length / URDF span;
    4096 / 2 pi by default); only timing and the relative shape depend on it. Returns [(t, q)], q in radians,
    first = q0 and last = q1. The model ignores the servos' tracking lag and load sag (setpoints only).
    """
    k = [float(steps_per_rad)] * len(q0) if isinstance(steps_per_rad, (int, float)) else [float(s) for s in steps_per_rad]
    start = [a * s for a, s in zip(q0, k)]
    goal = [b * s for b, s in zip(q1, k)]
    return [(t, [p / s for p, s in zip(pos, k)]) for t, pos in executed_path_steps(start, goal, per_motor_speed, per_motor_accel, dt)]


def deviation_from_line(path: Sequence[Sequence[float]], q0: Sequence[float], q1: Sequence[float]) -> float:
    """Largest Euclidean distance of any sample from the straight segment q0 -> q1 (same units as q)."""
    a = [float(v) for v in q0]
    d = [float(b) - float(x) for x, b in zip(q0, q1)]
    dd = sum(v * v for v in d)
    worst = 0.0
    for q in path:
        rel = [float(x) - y for x, y in zip(q, a)]
        s = 0.0 if dd == 0 else min(1.0, max(0.0, sum(r * v for r, v in zip(rel, d)) / dd))
        worst = max(worst, math.sqrt(sum((r - s * v) ** 2 for r, v in zip(rel, d))))
    return worst
