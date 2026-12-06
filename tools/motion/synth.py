"""Synthetic motion telemetry (docs/motion/TELEMETRY.md v1) for offline tests of bench.py and stopcheck.py.

No hardware, no network, no placo: a numpy model of 8 ST3215 servos following trapezoidal profiles (the servo's own
speed/accel profile: goal speed in steps/s, accel register x 100 steps/s^2), sampled at 50 Hz, with the faults the
safety protocol has to catch injected on purpose. Positions are integer steps and `q_rad` is derived from them through
the frozen-arc map, exactly as the live logger does, so the quantisation is realistic.

    python tools/motion/synth.py --out /tmp/synth            # every scenario -> /tmp/synth/<name>.jsonl
    python tools/motion/synth.py --out /tmp/synth unsync     # one scenario
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tlog import STEPS_PER_REV, StepMapper, urdf_limits  # noqa: E402

T0 = 1_765_000_000.0  # a fixed epoch: fixtures are byte-identical run to run
DT = 0.02  # 50 Hz station frames
ACCEL_UNIT = 100.0  # steps/s^2 per accel-register unit (Feetech STS/ST3215)
SPEED_MAX = 3000.0  # steps/s used when the speed register is 0 (= no limit)
CMD_LAG = 0.06  # the logger polls the station command queue every 100 ms: cmd records land after the send

# A reachable, table-clear pose (tool ~13-20 cm above the table on the real model) and a few targets around it.
Q_READY = np.radians([0.0, -20.0, 45.0, 0.0, 60.0, 0.0, 0.0, 20.0])
Q_A = np.radians([30.0, -10.0, 30.0, 10.0, 50.0, 5.0, 0.0, 20.0])
Q_B = np.radians([-25.0, -25.0, 55.0, -5.0, 70.0, -10.0, 10.0, 20.0])


def default_ranges(limits) -> dict[int, tuple[int, int]]:
    """Frozen arcs centred on 2048 whose length matches each joint's URDF span (1 step = 360/4096 deg)."""
    out = {}
    for c, (lo, hi) in enumerate(limits):
        arc = int(round((hi - lo) / (2 * math.pi) * STEPS_PER_REV))
        rmin = (2048 - arc // 2) % STEPS_PER_REV
        out[c + 1] = (rmin, (rmin + arc) % STEPS_PER_REV)
    return out


def trapezoid(t: float, d: float, v: float, a: float) -> tuple[float, float, bool]:
    """(distance covered, speed, still moving) of a trapezoidal profile over |d| steps at time t >= 0."""
    d_abs = abs(d)
    if d_abs == 0 or v <= 0 or a <= 0:
        return 0.0, 0.0, False
    sign = 1.0 if d >= 0 else -1.0
    if d_abs <= v * v / a:  # triangular
        ta = math.sqrt(d_abs / a)
        vp, tc = a * ta, 0.0
    else:
        ta, vp = v / a, v
        tc = (d_abs - v * v / a) / v
    total = 2 * ta + tc
    if t <= 0:
        return 0.0, 0.0, True
    if t >= total:
        return sign * d_abs, 0.0, False
    if t < ta:
        return sign * 0.5 * a * t * t, sign * a * t, True
    if t < ta + tc:
        return sign * (0.5 * a * ta * ta + vp * (t - ta)), sign * vp, True
    td = total - t
    return sign * (d_abs - 0.5 * a * td * td), sign * a * td, True


def profile_duration(d: float, v: float, a: float) -> float:
    d_abs = abs(d)
    if d_abs == 0:
        return 0.0
    if d_abs <= v * v / a:
        return 2 * math.sqrt(d_abs / a)
    return 2 * v / a + (d_abs - v * v / a) / v


class Synth:
    """Build one telemetry session record by record. State is per motor (index 0..7 = motor 1..8)."""

    def __init__(self, q0=Q_READY, *, t0: float = T0, seed: int = 0, note: str = "synthetic", torque: int = 1,
                 dt: float = DT, dither: int = 0):
        """dt: frame period (the live station ran at ~114 Hz on 2026-12-06, the logger's nominal is 50 Hz);
        dither: +-steps of encoder noise added to every logged position (q_rad follows the dithered steps)."""
        self.dt, self.dither = dt, dither
        self.limits = urdf_limits()
        self.ranges = default_ranges(self.limits)
        self.mapper = StepMapper(self.ranges, self.limits)
        self.rng = np.random.default_rng(seed)
        self.t = t0
        self.stamp_ns = 5_000_000_000_000
        self.steps = self.mapper.angles_to_steps(np.asarray(q0, float))[0].astype(float)
        self.goal = self.steps.round().astype(int)
        self.torque = np.full(8, torque, int)
        self.volt = np.full(8, 12.4)
        self.temp = np.full(8, 31.0)
        self.status = np.zeros(8, int)
        self.load = np.zeros(8)
        self.speed_reg = np.full(8, 600)
        self.accel_reg = np.full(8, 30)
        self.err: list[str | None] = [None] * 8
        self.truncated = np.zeros(8, bool)
        self.records: list[dict] = [{
            "type": "meta", "t": self.t, "v": 1, "bus": "SYNTH0001", "source": "synth", "station": "offline",
            "ranges": {str(i): list(r) for i, r in self.ranges.items()}, "offsets": {}, "note": note}]
        self._moves = 0

    # -- primitives ------------------------------------------------------------------------------------------------

    @property
    def q(self) -> np.ndarray:
        """Joint angles as the logger would compute them (from the integer steps)."""
        return self.mapper.steps_to_angles(self.steps.round())[0]

    def frame(self, speed=None, moving=None) -> None:
        """One servo record at the current time, then advance the clock by dt."""
        pos = self.steps.round().astype(int)
        if self.dither:
            pos = pos + self.rng.integers(-self.dither, self.dither + 1, 8)
        pos = np.mod(pos, STEPS_PER_REV)
        q = self.mapper.steps_to_angles(pos)[0]
        speed = np.zeros(8) if speed is None else speed
        moving = np.zeros(8, int) if moving is None else moving
        motors = []
        for c in range(8):
            if self.truncated[c]:
                motors.append({"id": c + 1, "err": self.err[c] or "truncated", "stamp_ns": self.stamp_ns})
                continue
            motors.append({
                "id": c + 1, "pos": int(pos[c]), "goal": int(self.goal[c]), "speed": int(round(speed[c])),
                "load": int(round(self.load[c] + self.rng.normal(0, 3))), "current": int(abs(self.load[c]) // 10 + 2),
                "volt": round(float(self.volt[c]), 1), "temp": int(self.temp[c]), "status": int(self.status[c]),
                "torque": int(self.torque[c]), "moving": int(moving[c]), "stamp_ns": self.stamp_ns,
                "err": self.err[c]})
        self.records.append({"type": "servo", "t": round(self.t, 4), "age_ms": 4.0, "m": motors,
                             "q_rad": None if self.truncated.any() else [round(float(x), 5) for x in q]})
        self.t += self.dt
        self.stamp_ns += int(self.dt * 1e9)

    def hold(self, seconds: float) -> None:
        for _ in range(int(round(seconds / self.dt))):
            self.frame()

    def cmd(self, address: int, motors: dict[int, int], *, at: float | None = None, kind: str = "sync_write",
            bus: str = "SYNTH0001") -> None:
        t = (self.t if at is None else at) + CMD_LAG
        self.records.append({"type": "cmd", "t": round(t, 4), "kind": kind, "bus": bus, "address": address,
                             "motors": {str(k): int(v) for k, v in motors.items()}})

    def event(self, kind: str, id_=None, **detail) -> None:
        self.records.append({"type": "event", "t": round(self.t, 4), "kind": kind, "id": id_, "detail": detail})

    def comm(self, kind: str, gap_ms=None, motor=None, detail="") -> None:
        self.records.append({"type": "comm", "t": round(self.t, 4), "kind": kind, "gap_ms": gap_ms, "motor": motor,
                             "detail": detail})

    def gap(self, seconds: float) -> None:
        """No station frames for `seconds` (the logger writes a frame_gap comm record when frames resume)."""
        self.t += seconds
        self.stamp_ns += int(seconds * 1e9)
        self.comm("frame_gap", gap_ms=round((seconds + self.dt) * 1000, 1))

    # -- a move ----------------------------------------------------------------------------------------------------

    def move(self, q_goal, *, sync: bool = True, speed: int = 600, accel: int = 30, status: str = "reached",
             id_: str | None = None, target_xyz=None, plan_ms: float = 42.0, pred_clearance: float = 0.05,
             stage: str = "test", lag: float = 0.02, motors=(1, 2, 3, 4, 5, 6, 7, 8), settle: float = 0.3,
             during=None, goal_write: bool = True) -> str:
        """Drive `motors` to q_goal with the servo profile. sync=True scales each joint's speed/accel by its share of
        the longest move (every joint arrives together: the straight joint path); sync=False gives every joint the
        same speed/accel (the bug: short joints finish first). `during(synth, t_rel)` may mutate state per frame."""
        self._moves += 1
        id_ = id_ or f"m{self._moves}"
        q_goal = np.asarray(q_goal, float)
        q_start = self.q.copy()
        idx = [m - 1 for m in motors]
        start_steps = self.steps.copy()
        goal_steps = self.mapper.angles_to_steps(q_goal)[0]
        d = np.zeros(8)
        for c in idx:
            dd = (goal_steps[c] - start_steps[c]) % STEPS_PER_REV
            d[c] = dd - STEPS_PER_REV if dd > STEPS_PER_REV / 2 else dd
        a_steps = accel * ACCEL_UNIT
        v = np.full(8, float(speed or SPEED_MAX))
        a = np.full(8, a_steps)
        if sync and np.abs(d).max() > 0:
            share = np.abs(d) / np.abs(d).max()
            v, a = v * share, a * share
        speeds = {c + 1: max(1, int(round(v[c]))) for c in idx}
        self.event("move_start", id_, target_xyz=None if target_xyz is None else list(map(float, target_xyz)),
                   target_rpy=None, q_start_rad=[round(float(x), 5) for x in q_start],
                   q_goal_rad=[round(float(x), 5) for x in q_goal],
                   speed=[speeds.get(i, 0) for i in range(1, 9)] if sync else speed, accel=accel,
                   pred_min_clearance_m=pred_clearance, plan_ms=plan_ms, stage=stage)
        t_send = self.t
        self.cmd(0x28, {i: 1 for i in motors}, at=t_send)
        self.cmd(0x2E, speeds, at=t_send)
        self.cmd(0x29, {i: accel for i in motors}, at=t_send)
        self.cmd(0x2A, {i: int(goal_steps[i - 1]) for i in motors}, at=t_send)
        self.torque[idx] = 1
        if goal_write:
            self.goal[idx] = goal_steps[idx]
        total = max(profile_duration(d[c], v[c], a[c]) for c in idx) if idx else 0.0
        t_rel = 0.0
        while t_rel < total + lag + settle:
            spd = np.zeros(8)
            mov = np.zeros(8, int)
            for c in idx:
                if not self.torque[c]:
                    continue
                x, sp, moving = trapezoid(t_rel - lag, d[c], v[c], a[c])
                self.steps[c] = start_steps[c] + x
                spd[c], mov[c] = sp, int(moving)
                self.load[c] = 40.0 * (1 if moving else 0.4)
            if during is not None:
                during(self, t_rel)
            self.frame(spd, mov)
            t_rel += self.dt
        final = self.q
        self.event("move_end", id_, status=status, duration_ms=round(t_rel * 1000),
                   final_err_rad=[round(float(x), 5) for x in final - q_goal], reason="")
        return id_

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for r in self.records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        return path


# -- scenarios ---------------------------------------------------------------------------------------------------------
# Each returns a Synth whose fault (if any) sits at a known time; the tests assert bench/stopcheck find it there.


def smooth(**kw) -> Synth:
    """Negative control: two synchronized moves and holds; nothing to flag. kw: Synth options (dt, dither)."""
    s = Synth(note="smooth synchronized moves", **kw)
    s.hold(0.4)
    s.move(Q_A, sync=True, id_="smooth-1", target_xyz=[0.20, 0.10, 0.10])
    s.hold(0.4)
    s.move(Q_B, sync=True, id_="smooth-2", target_xyz=[0.18, -0.08, 0.08])
    s.hold(0.4)
    return s


def unsync() -> Synth:
    """The same first move with one speed for every joint (bug 2): joints arrive at different times."""
    s = Synth(note="unsynchronized move: one speed/accel for all joints")
    s.hold(0.4)
    s.move(Q_A, sync=False, id_="unsync-1", target_xyz=[0.20, 0.10, 0.10])
    s.hold(0.4)
    return s


def voltage_collapse() -> Synth:
    """Mid-move the supply sags to 9.4 V for 300 ms: voltage flag on every servo, J2/J3 brown out (torque off,
    no command) and sag under gravity. The move ends as a fault."""
    s = Synth(note="voltage dip collapse")
    s.hold(0.4)
    marks = {}

    def during(sy: Synth, t_rel: float) -> None:
        if 0.30 <= t_rel < 0.60:
            sy.volt[:] = 9.4
            sy.status[:] = 0x01
            if "dip" not in marks:
                marks["dip"] = sy.t
                sy.torque[[1, 2]] = 0
        elif t_rel >= 0.60:
            sy.volt[:] = 12.3
            sy.status[:] = 0
        if t_rel >= 0.30:
            sy.steps[1] -= 8  # J2 falls ~0.7 deg per frame with no torque
            sy.steps[2] += 5

    s.move(Q_A, sync=True, id_="vdip-1", status="fault", during=during)
    s.hold(0.4)
    s.dip_t = marks["dip"]
    return s


def overload() -> Synth:
    """Holding a pose, J3 pushes on something at 32 % load for 2.2 s; its overload protection trips (status bit 5),
    output drops to 20 %, the joint sags with torque still on, then torque reads off without a command (collapse)."""
    s = Synth(Q_A, note="overload then torque-off")
    s.hold(0.4)
    s.load[2] = 320.0
    s.hold(2.2)
    s.status[2] = 0x20
    s.overload_t = s.t
    for _ in range(30):  # 0.6 s sagging with torque on
        s.steps[2] -= 6
        s.frame()
    s.torque[2] = 0
    s.torque_off_t = s.t
    s.load[2] = 0.0
    for _ in range(20):
        s.steps[2] -= 10
        s.frame()
    s.hold(0.4)
    return s


def frame_gap() -> Synth:
    """A 250 ms hole in the station frames, then motor 5 fails 3 reads in a row and motor 6's entry is truncated
    for 2 frames."""
    s = Synth(note="frame gap and failed reads")
    s.hold(0.4)
    s.gap_start_t = s.t - s.dt  # last frame before the hole
    s.gap(0.25)
    s.hold(0.3)
    s.err_t = s.t
    s.err[4] = "SEK_TIMEOUT: no response"
    s.hold(3 * s.dt)
    s.err[4] = None
    s.hold(0.2)
    s.trunc_t = s.t
    s.truncated[5] = True
    s.err[5] = "truncated"
    s.hold(2 * s.dt)
    s.truncated[5] = False
    s.err[5] = None
    s.hold(0.4)
    return s


def ik_flip() -> Synth:
    """Two consecutive planned goals 4 mm apart at the tool whose wrist roll (J7) differs by 170 deg: an IK branch
    flip (J7 barely moves the tool point, so the real FK agrees with the logged targets)."""
    s = Synth(note="IK flip between consecutive goals")
    s.hold(0.2)
    s.move(Q_A, sync=True, id_="flip-1", target_xyz=[0.20, 0.10, 0.10])
    s.hold(0.2)
    flipped = Q_A.copy()
    flipped[6] -= math.radians(170.0)  # J7 swings to the other branch
    s.move(flipped, sync=True, id_="flip-2", target_xyz=[0.203, 0.102, 0.101], speed=1500, accel=100)
    s.hold(0.2)
    return s


def commanded_release() -> Synth:
    """Negative control for collapse: the operator switches torque off (cmd 0x28 = 0). The cmd record lands
    after the frames that show torque off (logger poll lag); this must not read as a collapse."""
    s = Synth(Q_A, note="commanded torque release")
    s.hold(0.4)
    s.release_t = s.t
    s.cmd(0x28, {i: 0 for i in range(1, 9)})  # t + CMD_LAG: logged after the torque-off frames
    s.torque[:] = 0
    for _ in range(25):
        s.steps[1] -= 4  # the arm settles down with torque off: expected, not a fault
        s.frame()
    s.hold(0.3)
    return s


def oscillation() -> Synth:
    """A move whose J2 rings around its goal (+-2 deg at 4 Hz for 1 s): direction reversals and jerk."""
    s = Synth(note="oscillation after arrival")
    s.hold(0.2)
    base = {}

    def during(sy: Synth, t_rel: float) -> None:
        if t_rel >= 1.0 and "j2" not in base:
            base["j2"] = sy.steps[1]
        if "j2" in base and t_rel < 2.0:
            sy.steps[1] = base["j2"] + 23 * math.sin(2 * math.pi * 4 * (t_rel - 1.0))

    s.move(Q_A, sync=True, id_="osc-1", during=during, settle=1.3)
    s.hold(0.3)
    return s


def readback() -> Synth:
    """A goal write the servo never took: motor 4's goal register keeps its old value after the cmd."""
    s = Synth(note="goal write not taken by motor 4")
    s.hold(0.3)
    s.write_t = s.t
    old = int(s.goal[3])
    s.cmd(0x2A, {i: int(s.goal[i - 1]) for i in range(1, 9)} | {4: old + 200})
    s.hold(1.0)
    s.readback_motor, s.readback_old = 4, old
    return s


def stalled() -> Synth:
    """One reached and one stalled move (success rate 1/2), plus a move_start that never ends."""
    s = Synth(note="stalled and incomplete")
    s.hold(0.2)
    s.move(Q_A, id_="ok-1")
    s.hold(0.2)
    s.move(Q_B, id_="stall-1", status="stalled")
    s.hold(0.2)
    s.event("move_start", "lost-1", q_start_rad=list(map(float, s.q)), q_goal_rad=list(map(float, Q_A)), plan_ms=55.0)
    s.hold(0.3)
    return s


def no_events() -> Synth:
    s = Synth(note="servo frames only")
    s.hold(1.0)
    return s


SCENARIOS = {f.__name__: f for f in (smooth, unsync, voltage_collapse, overload, frame_gap, ik_flip,
                                     commanded_release, oscillation, readback, stalled, no_events)}


def write_malformed(path: str | Path) -> Path:
    """A smooth session with junk mixed in: non-JSON, a JSON array, records without t or type, a truncated line,
    q_rad null, a servo record with a non-list `m`, a move_end without a start."""
    s = smooth()
    lines = [json.dumps(r, separators=(",", ":")) for r in s.records]
    junk = ["garbage", "[1,2,3]", '{"type":"servo"}', '{"t":1}', '{"type":"servo","t":"x","m":[]}',
            lines[5][: len(lines[5]) // 2], '{"type":"servo","t":1765000000.5,"m":null}', ""]
    out = lines[:3] + junk + lines[3:]
    for k, ln in enumerate(out):
        if '"type":"servo"' in ln and k % 7 == 0 and ln.startswith("{") and ln.endswith("}"):
            rec = json.loads(ln)
            rec["q_rad"] = None
            out[k] = json.dumps(rec, separators=(",", ":"))
    out.append(json.dumps({"type": "event", "t": s.t + 1, "kind": "move_end", "id": "orphan",
                           "detail": {"status": "reached", "duration_ms": 10}}))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="directory for <scenario>.jsonl files")
    p.add_argument("scenarios", nargs="*", help=f"default: all of {', '.join(SCENARIOS)} and malformed")
    a = p.parse_args(argv)
    names = a.scenarios or [*SCENARIOS, "malformed"]
    for name in names:
        if name == "malformed":
            print(write_malformed(Path(a.out) / "malformed.jsonl"))
        elif name in SCENARIOS:
            print(SCENARIOS[name]().write(Path(a.out) / f"{name}.jsonl"))
        else:
            p.error(f"unknown scenario {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
