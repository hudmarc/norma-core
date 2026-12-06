"""Evaluate the stop conditions of the safety protocol over telemetry logs, offline, and list every violation.

    uv run --project software/station/examples/elrobot-ik-api python tools/motion/stopcheck.py logs/motion/X.jsonl \
        [--json out.json] [--around T [--window 2] [--motors 2,3]]

Rules (defaults = the lead's protocol and telemetry_logger's live Watchdog; all overridable, see --help):
  tracking     error > 5 deg for >= 200 ms, torque on, joints 1-7 (the gripper's grasp squeeze is ~5.3 deg by design;
               --track-gripper 1 includes it). Two references (the v1 log has no time-parametrised
               reference trajectory, so the executor's own reference cannot be rebuilt):
                 hold  a servo that reports not moving vs its goal register (stalled short, sagging, blocked);
                 path  inside a move (move_start..move_end with q_start_rad/q_goal_rad): each joint vs the straight
                       joint path q_start -> q_goal at the same progress (what the arm API's path check validated;
                       unsynchronised joints and sag both show here).
  voltage      any servo below 10.2 V; every dip is listed with its frame count, and it is a stop when it lasts
               >= 2 frames (one corrupted sample must not stop the arm). volt 0 = not read, ignored.
  temperature  any servo above 60 C
  status       any bit of status register 0x41 (voltage, angle sensor, overheat, overcurrent, overload)
  comm         no station frame for > 100 ms; a station error or missing/truncated entry on the same motor in
               >= 2 consecutive frames; comm records station_error / reconnect
  torque_off   a motor that held torque reads torque off with no torque-off command logged within -0.5..+0.25 s
               (cmd records carry the logger's poll time, up to ~100 ms after the send): collapse
  readback     the goal register differs from the last commanded goal (cmd 0x2A) by > 2 steps for >= 2 frames,
               from 0.3 s after the command; or torque commanded on never reads on. Writes that bypass the station
               command queue (leader->follower mirroring) are not in the log: expect readback hits while mirroring.

--around T prints every signal within +-window s of T (absolute Unix time, or seconds from the session start
when T < 1e8): servo frames (pos/goal, V, C, status, torque, load per motor) interleaved with cmd/comm/event records.

Exit status: 1 when a stop-severity violation was found, 0 otherwise (2 on usage errors).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tlog import (  # noqa: E402
    ADDR_GOAL,
    ADDR_NAMES,
    ADDR_TORQUE,
    ARM,
    STEP_DEG,
    Servo,
    Session,
    cmd_writes,
    decode_status,
    jsonable,
    pair_moves,
    read_session,
    servo_arrays,
    step_distance,
    torque_drops,
    vec,
)


@dataclass
class Rules:
    track_deg: float = 5.0
    track_ms: float = 200.0
    volt_min: float = 10.2
    volt_frames: int = 2
    temp_max: float = 60.0
    gap_ms: float = 100.0
    err_frames: int = 2
    torque_cmd_before_s: float = 0.5
    torque_cmd_after_s: float = 0.25
    readback_steps: float = 2.0
    readback_grace_s: float = 0.3
    readback_frames: int = 2
    progress_min_deg: float = 5.0  # joints travelling at least this set a move's progress (path tracking)
    # The gripper (motor 8) is left out of tracking: a grasp holds it gripper_squeeze_steps (60 ~ 5.3 deg) past
    # where the jaws stopped, by design. 1 = include it.
    track_gripper: int = 0


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index pairs of consecutive True runs."""
    out, start = [], None
    for k, v in enumerate(mask):
        if v and start is None:
            start = k
        elif not v and start is not None:
            out.append((start, k - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _viol(rule, motor, t0, t1, value, n, severity="stop", detail="", **extra) -> dict:
    return {"rule": rule, "motor": motor, "t_start": float(t0), "duration_ms": round((t1 - t0) * 1000, 1),
            "value": value, "frames": int(n), "severity": severity, "detail": detail, **extra}


# -- rules -------------------------------------------------------------------------------------------------------------

def check_voltage(sv: Servo, r: Rules) -> list[dict]:
    out = []
    v = sv.f["volt"]
    for c in range(8):
        for a, b in runs(np.isfinite(v[:, c]) & (v[:, c] < r.volt_min)):
            n = b - a + 1
            out.append(_viol("voltage", c + 1, sv.t[a], sv.t[b], round(float(np.nanmin(v[a:b + 1, c])), 2), n,
                             "stop" if n >= r.volt_frames else "info",
                             f"< {r.volt_min} V" + ("" if n >= r.volt_frames else f" for {n} frame(s) (< {r.volt_frames})")))
    return out


def check_temperature(sv: Servo, r: Rules) -> list[dict]:
    out = []
    v = sv.f["temp"]
    for c in range(8):
        for a, b in runs(np.isfinite(v[:, c]) & (v[:, c] > r.temp_max)):
            out.append(_viol("temperature", c + 1, sv.t[a], sv.t[b], float(np.nanmax(v[a:b + 1, c])), b - a + 1,
                             detail=f"> {r.temp_max} C"))
    return out


def check_status(sv: Servo, r: Rules) -> list[dict]:
    out = []
    v = sv.f["status"]
    for c in range(8):
        col = v[:, c]
        nz = np.isfinite(col) & (col != 0)
        for a, b in runs(nz):
            vals = sorted({int(x) for x in col[a:b + 1]})
            flags = sorted({f for x in vals for f in decode_status(x)})
            out.append(_viol("status", c + 1, sv.t[a], sv.t[b], [f"0x{x:02x}" for x in vals], b - a + 1,
                             detail="status 0x41: " + ", ".join(flags)))
    return out


def check_comm(s: Session, sv: Servo, r: Rules) -> list[dict]:
    out = []
    if len(sv) > 1:
        g = np.diff(sv.t) * 1000
        for k in np.flatnonzero(g > r.gap_ms):
            out.append(_viol("comm", None, sv.t[k], sv.t[k + 1], round(float(g[k]), 1), 0,
                             detail=f"no station frame for {g[k]:.0f} ms (> {r.gap_ms:g})"))
    gap_ends = [v["t_start"] + v["duration_ms"] / 1000 for v in out]
    for rec in s.comm:
        kind = rec.get("kind")
        if kind in ("station_error", "reconnect"):
            out.append(_viol("comm", rec.get("motor"), rec["t"], rec["t"], rec.get("detail"), 0,
                             detail=f"comm record {kind}"))
        elif kind == "frame_gap":
            gap = rec.get("gap_ms")
            if isinstance(gap, (int, float)) and gap > r.gap_ms and not any(abs(e - rec["t"]) < 0.15 for e in gap_ends):
                out.append(_viol("comm", None, rec["t"] - gap / 1000, rec["t"], gap, 0,
                                 detail=f"logger frame_gap {gap:.0f} ms (no servo frames around it in this log)"))
    # failed reads: a station error, or the motor missing / truncated, in consecutive frames
    for c in range(8):
        bad = np.array([(not sv.present[k, c]) or (sv.err[k, c] is not None) or not np.isfinite(sv.f["pos"][k, c])
                        for k in range(len(sv))], bool)
        for a, b in runs(bad):
            n = b - a + 1
            if n >= r.err_frames:
                texts = sorted({str(e) for e in sv.err[a:b + 1, c] if e is not None}) or ["missing"]
                out.append(_viol("comm", c + 1, sv.t[a], sv.t[b], "; ".join(texts), n,
                                 detail=f"{n} consecutive failed reads (>= {r.err_frames})"))
    return out


def check_torque_off(s: Session, sv: Servo, r: Rules) -> list[dict]:
    out = []
    for d in torque_drops(s, sv, before_s=r.torque_cmd_before_s, after_s=r.torque_cmd_after_s):
        if d["commanded"]:
            out.append(_viol("torque_off", d["motor"], d["t"], d["t"], 0, 1, "info",
                             f"commanded (cmd logged at {d['cmd_t']:.3f})", sag_deg_1s=d["sag_deg_1s"]))
        else:
            note = "" if d["cmd_stream"] else " (log has no cmd records: cannot rule out a command)"
            out.append(_viol("torque_off", d["motor"], d["t"], d["t"], 0, 1, "stop",
                             f"torque off without a torque-off command: collapse{note}", sag_deg_1s=d["sag_deg_1s"],
                             held_s=d["held_s"]))
    return out


def path_deviation_deg(Q: np.ndarray, q0: np.ndarray, q1: np.ndarray, on: np.ndarray, min_travel_deg: float) -> np.ndarray:
    """Per frame and joint: |q - (q0 + s (q1 - q0))| in deg, where s is the move's progress at that frame, estimated
    robustly as the median progress of the joints that travel >= min_travel_deg with torque on (a limp or blocked
    joint must not drag the reference of the others). Falls back to the least-squares projection when no joint
    travels that far."""
    d = q1 - q0
    big = np.abs(np.degrees(d)) >= min_travel_deg
    if big.any():
        P = (Q[:, big] - q0[big]) / d[big]
        P = np.where(on[:, big], P, np.nan)
        s_ = np.nanmedian(np.where(np.isfinite(P).any(axis=1)[:, None], P, 0.0), axis=1)
    else:
        dd = float(d @ d)
        s_ = np.zeros(len(Q)) if dd == 0 else (Q - q0) @ d / dd
    s_ = np.clip(s_, 0.0, 1.0)
    return np.degrees(np.abs(Q - (q0 + s_[:, None] * d)))


def check_tracking(s: Session, sv: Servo, r: Rules) -> list[dict]:
    out = []
    if not len(sv):
        return out
    thr_steps = r.track_deg / STEP_DEG
    on = sv.f["torque"] >= 1
    # hold: a servo that says it is not moving, vs its goal register
    still = ~(sv.f["moving"] >= 1)
    err = step_distance(sv.f["pos"], sv.f["goal"])
    for c in range(8 if r.track_gripper else ARM):
        mask = on[:, c] & still[:, c] & np.isfinite(err[:, c]) & (err[:, c] > thr_steps)
        for a, b in runs(mask):
            if (sv.t[b] - sv.t[a]) * 1000 >= r.track_ms:
                out.append(_viol("tracking", c + 1, sv.t[a], sv.t[b], round(float(err[a:b + 1, c].max() * STEP_DEG), 2),
                                 b - a + 1, detail=f"hold: not moving, {err[a:b + 1, c].max():.0f} steps from its goal "
                                                   f"(> {r.track_deg} deg for >= {r.track_ms:g} ms)"))
    # path: inside moves, deviation from the straight joint path at the same progress
    for m in pair_moves(s.event):
        q0, q1 = vec(m.start.get("q_start_rad"), 8), vec(m.start.get("q_goal_rad"), 8)
        if q0 is None or q1 is None or m.t_start is None:
            continue
        t_end = m.t_end if m.t_end is not None else float(sv.t[-1])
        idx = sv.window(m.t_start, t_end)
        idx = idx[np.all(np.isfinite(sv.q[idx, :ARM]), axis=1)]
        if not len(idx):
            continue
        Q = sv.q[idx, :ARM]
        dev = path_deviation_deg(Q, q0[:ARM], q1[:ARM], on[idx, :ARM], r.progress_min_deg)
        dev = np.where(on[idx, :ARM], dev, 0.0)  # a limp joint is the torque_off rule's business
        for c in range(ARM):
            for a, b in runs(dev[:, c] > r.track_deg):
                ta, tb = sv.t[idx[a]], sv.t[idx[b]]
                if (tb - ta) * 1000 >= r.track_ms:
                    out.append(_viol("tracking", c + 1, ta, tb, round(float(dev[a:b + 1, c].max()), 2), b - a + 1,
                                     detail=f"path: {dev[a:b + 1, c].max():.1f} deg off the straight joint path in move "
                                            f"{m.id} (> {r.track_deg} deg for >= {r.track_ms:g} ms)", move=m.id))
    return out


def check_readback(s: Session, sv: Servo, r: Rules) -> list[dict]:
    out = []
    if not len(sv):
        return out
    goals: dict[int, list[tuple[float, int]]] = {}
    torque_on: dict[int, list[float]] = {}
    for rec in s.cmd:
        for i, v in cmd_writes(rec).items():
            if v is None or not 1 <= i <= 8:
                continue
            if rec.get("address") == ADDR_GOAL:
                goals.setdefault(i, []).append((rec["t"], v))
            elif rec.get("address") == ADDR_TORQUE and v == 1:
                torque_on.setdefault(i, []).append(rec["t"])
    # cmd t is the logger's poll time: the next write may reach the servo up to torque_cmd_after_s before its record
    lead = r.torque_cmd_after_s
    for i, writes in goals.items():
        c = i - 1
        for n, (tc, val) in enumerate(writes):
            t_next, nxt = (writes[n + 1][0], writes[n + 1][1]) if n + 1 < len(writes) else (np.inf, None)
            idx = np.flatnonzero((sv.t >= tc + r.readback_grace_s) & (sv.t < t_next - lead))
            if not len(idx):
                continue
            diff = step_distance(sv.f["goal"][idx, c], val)
            bad = np.isfinite(diff) & (diff > r.readback_steps)
            if nxt is not None:
                bad &= ~(step_distance(sv.f["goal"][idx, c], nxt) <= r.readback_steps)
            for a, b in runs(bad):
                if b - a + 1 >= r.readback_frames:
                    out.append(_viol("readback", i, sv.t[idx[a]], sv.t[idx[b]], int(sv.f["goal"][idx[a], c]), b - a + 1,
                                     detail=f"goal register {int(sv.f['goal'][idx[a], c])} != commanded {val} "
                                            f"(cmd at {tc:.3f})", commanded=val))
    for i, times in torque_on.items():
        c = i - 1
        for n, tc in enumerate(times):
            t_next = times[n + 1] if n + 1 < len(times) else np.inf
            idx = np.flatnonzero((sv.t >= tc + r.readback_grace_s) & (sv.t < t_next))
            tq = sv.f["torque"][np.flatnonzero((sv.t >= tc - 0.25) & (sv.t < t_next)), c]
            if len(idx) >= r.readback_frames and not (tq >= 1).any() and np.isfinite(sv.f["torque"][idx, c]).any():
                out.append(_viol("readback", i, sv.t[idx[0]], sv.t[idx[-1]], 0, len(idx),
                                 detail=f"torque commanded on at {tc:.3f}, never reads on"))
    return out


def evaluate(s: Session, r: Rules | None = None) -> dict:
    r = r or Rules()
    sv = servo_arrays(s)
    v = (check_tracking(s, sv, r) + check_voltage(sv, r) + check_temperature(sv, r) + check_status(sv, r)
         + check_comm(s, sv, r) + check_torque_off(s, sv, r) + check_readback(s, sv, r))
    v.sort(key=lambda x: (x["t_start"], x["rule"], x["motor"] or 0))
    t0 = s.t0 or 0.0
    for x in v:
        x["t_rel"] = round(x["t_start"] - t0, 3)
    counts: dict[str, int] = {}
    for x in v:
        if x["severity"] == "stop":
            counts[x["rule"]] = counts.get(x["rule"], 0) + 1
    return {"file": s.path, "t0": t0, "frames": len(sv), "bad_lines": s.bad_lines, "q_source": sv.q_source,
            "stops": sum(counts.values()), "by_rule": counts,
            "first_stop": next((x for x in v if x["severity"] == "stop"), None), "violations": v}


# -- around ------------------------------------------------------------------------------------------------------------

def around(s: Session, t: float, window: float = 2.0, motors=None, out=print) -> None:
    sv = servo_arrays(s)
    t0 = s.t0 or 0.0
    tc = t if t >= 1e8 else t0 + t
    motors = motors or list(range(1, 9))
    out(f"== {s.path}: signals within +-{window:g} s of t={tc:.3f} (t+{tc - t0:.3f} s)")
    out("   servo: m<id> pos/goal V C status torque load ('!' marks status != 0, torque off, or V < 10.2)")
    rows = []
    for k in sv.window(tc - window, tc + window):
        parts = []
        for i in motors:
            c = i - 1
            if not sv.present[k, c] or not np.isfinite(sv.f["pos"][k, c]):
                parts.append(f"m{i} --({sv.err[k, c] or 'missing'})")
                continue
            f = {key: sv.f[key][k, c] for key in ("pos", "goal", "volt", "temp", "status", "torque", "load")}
            bad = (np.isfinite(f["status"]) and f["status"] != 0) or f["torque"] == 0 or \
                (np.isfinite(f["volt"]) and f["volt"] < 10.2)
            parts.append(f"m{i} {f['pos']:.0f}/{f['goal']:.0f} {f['volt']:.1f}V {f['temp']:.0f}C "
                         f"s{int(f['status']) if np.isfinite(f['status']) else '-'} T{int(f['torque']) if np.isfinite(f['torque']) else '-'} "
                         f"L{f['load']:.0f}" + ("!" if bad else "") + (f" err={sv.err[k, c]}" if sv.err[k, c] else ""))
        rows.append((sv.t[k], 0, "servo " + " | ".join(parts)))
    for typ in ("cmd", "comm", "event"):
        for rec in getattr(s, typ):
            if tc - window <= rec["t"] <= tc + window:
                if typ == "cmd":
                    w = rec.get("motors")
                    txt = (f"cmd   {rec.get('kind')} {ADDR_NAMES.get(rec.get('address'), rec.get('address'))} "
                           f"{json.dumps(w, separators=(',', ':')) if w else ''}")
                elif typ == "comm":
                    txt = f"comm  {rec.get('kind')} gap_ms={rec.get('gap_ms')} motor={rec.get('motor')} {rec.get('detail') or ''}"
                else:
                    txt = f"EVENT {rec.get('kind')} id={rec.get('id')} {json.dumps(rec.get('detail'), separators=(',', ':'))[:300]}"
                rows.append((rec["t"], 1, txt))
    rows.sort(key=lambda x: (x[0], x[1]))
    for t_, _, txt in rows:
        out(f"  t+{t_ - t0:9.3f} ({t_ - tc:+7.3f}) {txt}")
    if not rows:
        out("  (nothing logged in this window)")


# -- report ------------------------------------------------------------------------------------------------------------

def report(res: dict, out=print, show_info: bool = True) -> None:
    out(f"\n== {res['file']}  frames {res['frames']}  q from {res['q_source']}"
        + (f"  bad lines {res['bad_lines']}" if res["bad_lines"] else ""))
    shown = [v for v in res["violations"] if show_info or v["severity"] == "stop"]
    if not shown:
        out("  no violations")
    for v in shown:
        motor = "-" if v["motor"] is None else f"m{v['motor']}"
        val = v["value"] if not isinstance(v["value"], float) else round(v["value"], 2)
        extra = f"  sag {v['sag_deg_1s']:.1f} deg/1s" if v.get("sag_deg_1s") is not None else ""
        out(f"  {'STOP' if v['severity'] == 'stop' else 'info'} t+{v['t_rel']:8.3f}s  {v['rule']:<11} {motor:<4} "
            f"{v['duration_ms']:>7.0f} ms {v['frames']:>4} fr  value {val}  {v['detail']}{extra}")
    out(f"  stops: {res['stops']} {res['by_rule']}")
    if res["first_stop"]:
        f = res["first_stop"]
        out(f"  first stop: t+{f['t_rel']:.3f}s {f['rule']} motor {f['motor']}  (--around {f['t_start']:.3f} for context)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--json", dest="json_out", help="write the violations as JSON here")
    p.add_argument("--around", type=float, help="print all signals around this time (Unix s, or s from session start)")
    p.add_argument("--window", type=float, default=2.0, help="half-width of --around (s)")
    p.add_argument("--motors", default="", help="--around: only these motors, e.g. 2,3")
    p.add_argument("--stops-only", action="store_true", help="hide info-severity entries")
    for k, v in vars(Rules()).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = p.parse_args(argv)
    missing = [f for f in a.files if not Path(f).is_file()]
    if missing:
        p.error(f"not found: {missing}")
    rules = Rules(**{k: getattr(a, k) for k in vars(Rules())})
    motors = [int(x) for x in a.motors.split(",") if x.strip()] or None
    results = []
    print("stopcheck (offline, from telemetry files)")
    for f in a.files:
        s = read_session(f)
        res = evaluate(s, rules)
        results.append(res)
        report(res, show_info=not a.stops_only)
        if a.around is not None:
            around(s, a.around, a.window, motors)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(jsonable({"offline": True, "rules": vars(rules), "sessions": results}),
                                               indent=1, allow_nan=False))
        print(f"\nJSON -> {a.json_out}")
    return 1 if any(r["stops"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
