"""Read motion telemetry logs (docs/motion/TELEMETRY.md, v1) into arrays. Offline only: files in, numbers out.

Shared by bench.py and stopcheck.py. Tolerant by design: malformed lines, records without a numeric `t`, truncated
motor entries (`{"id", "err", "stamp_ns"}` only), `q_rad: null` and files without events are all accepted and
counted, never fatal.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
URDF = REPO / "hardware" / "elrobot" / "simulation" / "elrobot_follower.urdf"

MOTORS = (1, 2, 3, 4, 5, 6, 7, 8)
ARM = 7  # columns 0..6 = joints J1..J7, column 7 = gripper
STEPS_PER_REV = 4096
STEP_DEG = 360.0 / STEPS_PER_REV

# ST3215 register addresses (software/drivers/st3215/src/protocol/memory.rs)
ADDR_TORQUE = 0x28
ADDR_ACCEL = 0x29
ADDR_GOAL = 0x2A
ADDR_SPEED = 0x2E
ADDR_TORQUE_LIMIT = 0x30
ADDR_NAMES = {ADDR_TORQUE: "torque", ADDR_ACCEL: "accel", ADDR_GOAL: "goal", ADDR_SPEED: "speed",
              ADDR_TORQUE_LIMIT: "torque_limit"}
WRITE_KINDS = ("sync_write", "write", "reg_write")
# Command kinds after which the station switches torque itself (same list as the lead's telemetry_logger Watchdog).
TORQUE_SELF_KINDS = ("stop_auto_calibrate", "auto_calibrate", "freeze_calibration", "reset_calibration", "reset")

STATUS_BITS = {0: "voltage", 1: "angle_sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}

SERVO_FIELDS = ("pos", "goal", "speed", "load", "current", "volt", "temp", "status", "torque", "moving")

# MotorMapper.JOINT_DIRECTIONS (elrobot_ik/calibration/mapper.py): +1 J1-J7, -1 gripper.
JOINT_DIRECTIONS = (1, 1, 1, 1, 1, 1, 1, -1)
MIN_CALIBRATED_RANGE = 100


def decode_status(value) -> list[str]:
    """Names of the bits set in status register 0x41 (unknown bits as 'bitN')."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return []
    return [STATUS_BITS.get(b, f"bit{b}") for b in range(8) if v & (1 << b)]


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def cmd_value(v) -> int | None:
    """A cmd record's per-motor value: an int (the logger's little-endian decode), '0x..' hex, or raw LE hex bytes."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v):
        return int(v)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            if s.startswith("0x"):
                return int(s, 16)
            return int.from_bytes(bytes.fromhex(s), "little")
        except ValueError:
            return None
    return None


def cmd_writes(rec: dict) -> dict[int, int | None]:
    """motor id -> value of a write-type cmd record ({} for other kinds or malformed motors)."""
    if rec.get("kind") not in WRITE_KINDS:
        return {}
    motors = rec.get("motors")
    if not isinstance(motors, dict):
        return {}
    out = {}
    for k, v in motors.items():
        try:
            out[int(k)] = cmd_value(v)
        except (TypeError, ValueError):
            continue
    return out


def step_distance(a, b):
    """Shortest distance between encoder positions on the circle (numpy-friendly)."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % STEPS_PER_REV
    return np.minimum(d, STEPS_PER_REV - d)


@dataclass
class Session:
    path: str
    meta: dict | None = None
    servo: list[dict] = field(default_factory=list)
    cmd: list[dict] = field(default_factory=list)
    comm: list[dict] = field(default_factory=list)
    event: list[dict] = field(default_factory=list)
    lines: int = 0
    bad_lines: int = 0
    bad_examples: list[str] = field(default_factory=list)
    unknown_types: int = 0
    cmd_other_bus: int = 0  # cmd records for another bus (dropped)

    @property
    def t0(self) -> float | None:
        ts = [r["t"] for lst in (self.servo, self.cmd, self.comm, self.event) for r in lst[:1]]
        if self.meta is not None:
            ts.append(self.meta["t"])
        return min(ts) if ts else None


def read_session(path: str | Path) -> Session:
    s = Session(str(path))
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            s.lines += 1
            reason = None
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                rec, reason = None, "not JSON"
            if rec is not None and not isinstance(rec, dict):
                reason = "not an object"
            elif rec is not None and _num(rec.get("t")) is None:
                reason = "no numeric t"
            elif rec is not None and not isinstance(rec.get("type"), str):
                reason = "no type"
            if reason:
                s.bad_lines += 1
                if len(s.bad_examples) < 5:
                    s.bad_examples.append(f"line {lineno}: {reason}")
                continue
            rec["t"] = float(rec["t"])
            typ = rec["type"]
            if typ == "meta":
                if s.meta is None:
                    s.meta = rec
            elif typ == "servo":
                if isinstance(rec.get("m"), list):
                    s.servo.append(rec)
                else:
                    s.bad_lines += 1
                    if len(s.bad_examples) < 5:
                        s.bad_examples.append(f"line {lineno}: servo without m list")
            elif typ in ("cmd", "comm", "event"):
                getattr(s, typ).append(rec)
            else:
                s.unknown_types += 1
    # The logger records every command in the station queue, for every bus (a leader arm's too). Keep only this
    # session's bus (records without a bus, such as mirroring driver commands, are kept).
    bus = s.meta.get("bus") if s.meta else None
    if bus:
        mine = [r for r in s.cmd if r.get("bus") in (None, "", bus)]
        s.cmd_other_bus = len(s.cmd) - len(mine)
        s.cmd = mine
    for lst in (s.servo, s.cmd, s.comm, s.event):
        lst.sort(key=lambda r: r["t"])  # stable: equal times keep file order
    return s


# -- servo arrays ----------------------------------------------------------------------------------------------------

@dataclass
class Servo:
    """Servo frames as arrays: rows = frames (time order), columns = motors 1..8. NaN = not reported."""
    t: np.ndarray  # host time (s)
    stamp: np.ndarray  # station monotonic time (s), median over motors; NaN when absent
    f: dict[str, np.ndarray]  # SERVO_FIELDS -> (N, 8) float
    present: np.ndarray  # (N, 8) bool: the motor has an entry in the frame
    err: np.ndarray  # (N, 8) object: station error text or None
    q: np.ndarray  # (N, 8) rad, NaN when unknown
    q_source: str  # "logged" | "mapped" | "mixed" | "none"

    def __len__(self) -> int:
        return len(self.t)

    def window(self, t0: float, t1: float) -> np.ndarray:
        """Indices of frames with t0 <= t <= t1."""
        return np.flatnonzero((self.t >= t0) & (self.t <= t1))

    def timebase(self, idx: np.ndarray) -> np.ndarray:
        """Best timestamps for derivatives over frames idx: station stamps when present and increasing, else host t."""
        st = self.stamp[idx]
        if len(idx) > 1 and np.all(np.isfinite(st)) and np.all(np.diff(st) > 0):
            return st - st[0] + self.t[idx[0]]
        return self.t[idx]


def servo_arrays(s: Session, mapper: StepMapper | None = None) -> Servo:
    n = len(s.servo)
    f = {k: np.full((n, 8), np.nan) for k in SERVO_FIELDS}
    present = np.zeros((n, 8), bool)
    err = np.full((n, 8), None, dtype=object)
    q = np.full((n, 8), np.nan)
    t = np.array([r["t"] for r in s.servo], float)
    stamp = np.full(n, np.nan)
    logged_q = 0
    for k, rec in enumerate(s.servo):
        stamps = []
        for m in rec["m"]:
            if not isinstance(m, dict):
                continue
            try:
                i = int(m.get("id")) - 1
            except (TypeError, ValueError):
                continue
            if not 0 <= i < 8:
                continue
            present[k, i] = True
            for key in SERVO_FIELDS:
                v = _num(m.get(key))
                if v is not None:
                    f[key][k, i] = v
            e = m.get("err")
            err[k, i] = str(e) if e not in (None, "") else None
            sn = _num(m.get("stamp_ns"))
            if sn is not None and sn > 0:
                stamps.append(sn)
        if stamps:
            stamp[k] = float(np.median(stamps)) / 1e9
        qr = rec.get("q_rad")
        if isinstance(qr, list) and len(qr) == 8:
            vals = [_num(x) for x in qr]
            if all(v is not None for v in vals):
                q[k] = vals
                logged_q += 1
    # volt 0 = not read (the logger's watchdog treats it the same way)
    f["volt"][f["volt"] <= 0] = np.nan
    mapped = 0
    if mapper is None and s.meta is not None:
        mapper = StepMapper.from_meta(s.meta)
    if mapper is not None:
        missing = ~np.all(np.isfinite(q), axis=1)
        if missing.any():
            q[missing] = mapper.steps_to_angles(f["pos"][missing])
            mapped = int(np.all(np.isfinite(q[missing]), axis=1).sum())
    q_source = "none"
    if logged_q and mapped:
        q_source = "mixed"
    elif logged_q:
        q_source = "logged"
    elif mapped:
        q_source = "mapped"
    return Servo(t, stamp, f, present, err, q, q_source)


# -- steps <-> joint angles (same arc math as elrobot_ik.calibration.mapper, numpy only) ---------------------------

def urdf_limits(path: Path = URDF) -> list[tuple[float, float]]:
    root = ET.parse(path).getroot()
    out = []
    for i in MOTORS:
        j = root.find(f"joint[@name='rev_motor_0{i}']")
        lim = j.find("limit")
        out.append((float(lim.get("lower")), float(lim.get("upper"))))
    return out


def arc_length(lo: int, hi: int) -> int:
    return hi - lo if lo <= hi else (STEPS_PER_REV - lo) + hi


class StepMapper:
    """Steps <-> URDF joint angles over each motor's frozen arc [range_min, range_max] (wrap-aware), the same
    linear map as elrobot_ik's MotorMapper (verified against it in tests)."""

    def __init__(self, ranges: dict[int, tuple[int, int]], limits: list[tuple[float, float]] | None = None,
                 directions=JOINT_DIRECTIONS):
        self.ranges = {int(k): (int(v[0]), int(v[1])) for k, v in ranges.items()}
        self.limits = limits or urdf_limits()
        self.directions = directions

    @classmethod
    def from_meta(cls, meta: dict) -> StepMapper | None:
        r = meta.get("ranges") if isinstance(meta, dict) else None
        if not isinstance(r, dict):
            return None
        try:
            ranges = {int(k): (int(v[0]), int(v[1])) for k, v in r.items()}
        except (TypeError, ValueError, IndexError):
            return None
        if any(i not in ranges or arc_length(*ranges[i]) < MIN_CALIBRATED_RANGE for i in MOTORS):
            return None  # uncalibrated: no angles
        try:
            return cls(ranges)
        except (OSError, ET.ParseError, AttributeError):
            return None

    def _fraction(self, steps: np.ndarray, lo: int, hi: int) -> np.ndarray:
        length = arc_length(lo, hi)
        off = np.mod(steps - lo, STEPS_PER_REV)
        past_max = off - length
        before_min = STEPS_PER_REV - off
        out = off / length
        outside = off > length
        out = np.where(outside & (before_min < past_max), -before_min / length, out)
        out = np.where(outside & (before_min >= past_max), 1.0 + past_max / length, out)
        return out

    def steps_to_angles(self, steps: np.ndarray) -> np.ndarray:
        steps = np.atleast_2d(np.asarray(steps, float))
        out = np.full(steps.shape, np.nan)
        for c, i in enumerate(MOTORS):
            lo, hi = self.ranges[i]
            low, up = self.limits[c]
            p = self._fraction(steps[:, c], lo, hi)
            out[:, c] = up - p * (up - low) if self.directions[c] < 0 else low + p * (up - low)
        return out

    def angles_to_steps(self, q) -> np.ndarray:
        q = np.atleast_2d(np.asarray(q, float))
        out = np.zeros(q.shape, int)
        for c, i in enumerate(MOTORS):
            lo, hi = self.ranges[i]
            low, up = self.limits[c]
            p = (up - q[:, c]) / (up - low) if self.directions[c] < 0 else (q[:, c] - low) / (up - low)
            p = np.clip(p, 0.0, 1.0)
            out[:, c] = (lo + np.round(p * arc_length(lo, hi)).astype(int)) % STEPS_PER_REV
        return out


# -- moves -----------------------------------------------------------------------------------------------------------

@dataclass
class Move:
    id: str
    t_start: float | None  # None: a move_end without a move_start
    t_end: float | None  # None: the log has no move_end for this move
    start: dict  # move_start detail ({} when missing)
    end: dict  # move_end detail ({} when missing)
    has_id: bool = True

    @property
    def status(self) -> str:
        if self.t_start is not None and self.t_end is None:
            return "incomplete"
        return str(self.end.get("status", "unknown"))


def _detail(ev: dict) -> dict:
    d = ev.get("detail")
    return d if isinstance(d, dict) else {}


def pair_moves(events: list[dict]) -> list[Move]:
    """move_start/move_end pairs. An end takes the newest open start with its id, else (no id, or no start with
    that id) the newest open start without an id, else the newest open start. Moves run one at a time per arm, so
    an older start still open was abandoned (reported as `incomplete`)."""
    moves: list[Move] = []
    open_: list[Move] = []
    for n, ev in enumerate(e for e in events if e.get("kind") in ("move_start", "move_end")):
        mid = ev.get("id")
        mid = None if mid in (None, "") else str(mid)
        if ev["kind"] == "move_start":
            m = Move(mid or f"#{n}", ev["t"], None, _detail(ev), {}, mid is not None)
            moves.append(m)
            open_.append(m)
            continue
        m = None
        if mid is not None:
            m = next((x for x in reversed(open_) if x.has_id and x.id == mid), None)
            if m is None:
                m = next((x for x in reversed(open_) if not x.has_id), None)
        elif open_:
            m = open_[-1]
        if m is None:
            moves.append(Move(mid or f"#{n}", None, ev["t"], {}, _detail(ev), mid is not None))
            continue
        open_.remove(m)
        m.t_end, m.end = ev["t"], _detail(ev)
    moves.sort(key=lambda m: m.t_start if m.t_start is not None else m.t_end)
    return moves


def vec(x, n: int | None = None) -> np.ndarray | None:
    """A detail list as a float array, or None when absent/malformed."""
    if not isinstance(x, (list, tuple)):
        return None
    vals = [_num(v) for v in x]
    if any(v is None for v in vals) or (n is not None and len(vals) != n):
        return None
    return np.array(vals, float)


def finite(x) -> float | None:
    """A float for JSON: None for NaN/inf/None."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def jsonable(o):
    """Recursively convert numpy scalars/arrays and NaN/inf to JSON-safe values."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return finite(o)
    return o


# -- shared detectors (bench.py and stopcheck.py) ------------------------------------------------------------------

def torque_off_commands(s: Session) -> list[tuple[float, set[int] | None]]:
    """(t, motors) of every command that switches torque off: a 0x28 write of 0 (motors = those written 0), or a
    station flow that switches torque itself (calibration, reset: motors = None, meaning all)."""
    out = []
    for r in s.cmd:
        if r.get("kind") in TORQUE_SELF_KINDS:
            out.append((r["t"], None))
            continue
        if r.get("address") != ADDR_TORQUE:
            continue
        off = {i for i, v in cmd_writes(r).items() if v == 0}
        if off:
            out.append((r["t"], off))
    return out


def torque_drops(s: Session, sv: Servo, *, before_s: float = 0.5, after_s: float = 0.25,
                 sag_window_s: float = 1.0) -> list[dict]:
    """Every motor whose torque reads 1 then 0 (frames where the motor is missing/truncated are skipped).

    commanded: a torque-off command for that motor was logged within [-before_s, +after_s] of the first torque-off
    frame. Two-sided because cmd records carry the logger's poll time (up to ~100 ms after the send), so a command
    can be logged after the frame that already shows its effect. Uncommanded drops are collapse candidates.
    """
    offs = torque_off_commands(s)
    tq = sv.f["torque"]
    out = []
    for c in range(8):
        last, on_since = None, None
        for k in range(len(sv)):
            v = tq[k, c]
            if not np.isfinite(v):
                continue
            if v >= 1 and last != 1:
                on_since = float(sv.t[k])
            if v == 0 and last == 1:
                t = float(sv.t[k])
                cmd_t = next((tc for tc, ms in offs if t - before_s <= tc <= t + after_s and (ms is None or c + 1 in ms)),
                             None)
                win = sv.window(t, t + sag_window_s)
                sag = None
                if len(win) and np.isfinite(sv.q[k, c]) and np.isfinite(sv.q[win, c]).any():
                    sag = float(np.degrees(np.nanmax(np.abs(sv.q[win, c] - sv.q[k, c]))))
                elif len(win) and np.isfinite(sv.f["pos"][k, c]):
                    sag = float(np.nanmax(step_distance(sv.f["pos"][win, c], sv.f["pos"][k, c])) * STEP_DEG)
                out.append({"t": t, "motor": c + 1, "commanded": cmd_t is not None, "cmd_t": cmd_t,
                            "held_s": None if on_since is None else round(t - on_since, 3),
                            "sag_deg_1s": sag, "cmd_stream": bool(s.cmd)})
            last = int(v >= 1)
    out.sort(key=lambda d: d["t"])
    return out


def frame_gaps(sv: Servo) -> np.ndarray:
    """Host-time gaps (ms) between consecutive servo frames."""
    return np.diff(sv.t) * 1000.0 if len(sv) > 1 else np.zeros(0)


def percentile(x, p: float) -> float | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else None
