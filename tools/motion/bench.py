"""Motion benchmark over telemetry logs (docs/motion/TELEMETRY.md v1). Offline: reads files only, never the arm.

    uv run --project software/station/examples/elrobot-ik-api python tools/motion/bench.py logs/motion/*.jsonl \
        [--json out.json] [--no-fk] [--no-body] [--quiet]

Per move (move_start..move_end events) and overall:
  success      moves whose move_end status is "reached" / all moves (a move_start without move_end counts as failed)
  accuracy     final joint error (logged q vs q_goal_rad, deg), tool-point error via FK (mm), goal-register error (steps)
  clearance    predicted (pred_min_clearance_m) vs actual: lowest tool point z and lowest collision-mesh point (FK)
  smoothness   joint velocity/accel/jerk peak and RMS (smoothed finite differences), direction reversals, arrival
               spread (first..last moving joint settling), progress spread (0 = straight joint path) and path
               deviation (deg from the straight q_start->q_goal segment)
  IK flips     large joint change for a small tool move: between consecutive planned goals and within a move
  latency      plan_ms
  health       min voltage (+motors), max temperature (+motor), status-flag occurrences, torque drops on holding joints
               (uncommanded = collapse candidates, with sag), frame gaps (max, p99, count > 100 ms), commands per move
Each file is one session; overall numbers aggregate the sessions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tlog import (  # noqa: E402
    ADDR_NAMES,
    ARM,
    Move,
    Servo,
    Session,
    decode_status,
    finite,
    frame_gaps,
    jsonable,
    pair_moves,
    percentile,
    read_session,
    servo_arrays,
    step_distance,
    torque_drops,
    vec,
)


@dataclass
class Config:
    flip_deg: float = 45.0  # a joint changing more than this ...
    flip_mm: float = 30.0  # ... for a tool move smaller than this is an IK flip
    gap_ms: float = 100.0  # comms-lost threshold (stop protocol)
    reversal_dps: float = 2.0  # velocity deadband for direction reversals (deg/s)
    # Moving-average window applied before each differentiation, in ms (converted to an odd frame count from the
    # log's frame rate: 5 frames at 50 Hz, 11 at the ~114 Hz the station ran at on 2026-12-06). Peak jerk depends on
    # it: compare jerk only between runs analysed with the same window.
    smooth_ms: float = 100.0
    moving_deg: float = 2.0  # a joint moving less than this in a move is not "moving" (arrival spread)
    progress_min_deg: float = 5.0  # joints moving less than this are left out of the progress spread
    body_samples: int = 40  # collision-mesh clearance evaluated at up to this many frames per move
    cmd_tail_s: float = 0.15  # cmd records are logged up to ~100 ms after the send: count them this far past the end


class Kinematics:
    """Tool point FK and lowest body from elrobot_ik (placo). Raises ImportError when unavailable."""

    def __init__(self, body: bool = True):
        from elrobot_ik.kinematics.model import ElrobotModel

        self.model = ElrobotModel()
        self.body = None
        if body:
            from bodyclear import BodyModel

            self.body = BodyModel(self.model)

    def tool(self, q) -> np.ndarray:
        return self.model.fk(list(map(float, q)))[:3, 3].copy()

    def lowest_body(self, q) -> tuple[float, str] | None:
        return self.body.lowest(q) if self.body is not None else None


# -- signal helpers --------------------------------------------------------------------------------------------------

def smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Centered moving average along axis 0 with edge padding (n odd; n <= 1: unchanged)."""
    if n <= 1 or len(x) < 3:
        return x
    n = min(n | 1, len(x) if len(x) % 2 else len(x) - 1)
    pad = n // 2
    xp = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    c = np.cumsum(xp, axis=0)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), c], axis=0)
    return (c[n:] - c[:-n]) / n


def derivatives(t: np.ndarray, q: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Velocity, acceleration, jerk (per column) by smoothed finite differences."""
    if len(t) < 3:
        z = np.zeros_like(q)
        return z, z, z
    v = np.gradient(smooth(q, n), t, axis=0)
    a = np.gradient(smooth(v, n), t, axis=0)
    j = np.gradient(smooth(a, n), t, axis=0)
    return v, a, j


def reversals(v: np.ndarray, deadband: float) -> np.ndarray:
    """Per column: sign changes of v ignoring |v| <= deadband."""
    out = np.zeros(v.shape[1], int)
    for c in range(v.shape[1]):
        last = 0
        for x in v[:, c]:
            s = 1 if x > deadband else -1 if x < -deadband else 0
            if s and last and s != last:
                out[c] += 1
            if s:
                last = s
    return out


def settle_times(t: np.ndarray, q: np.ndarray, q_end: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """Per column: time of the first frame from which |q - q_end| stays <= tol (NaN if never)."""
    out = np.full(q.shape[1], np.nan)
    for c in range(q.shape[1]):
        outside = np.flatnonzero(np.abs(q[:, c] - q_end[c]) > tol[c])
        if len(outside) == 0:
            out[c] = t[0]
        elif outside[-1] + 1 < len(t):
            out[c] = t[outside[-1] + 1]
    return out


def seg_distance(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance of each row of q from the segment a->b."""
    d = b - a
    dd = float(d @ d)
    s = np.zeros(len(q)) if dd == 0 else np.clip((q - a) @ d / dd, 0.0, 1.0)
    return np.linalg.norm(q - (a + s[:, None] * d), axis=1)


def _r(x, nd=2):
    x = finite(x)
    return None if x is None else round(x, nd)


# -- per move --------------------------------------------------------------------------------------------------------

def analyze_move(m: Move, sess: Session, sv: Servo, drops: list[dict], kin: Kinematics | None, cfg: Config,
                 next_start: float | None) -> dict:
    t_last = float(sv.t[-1]) if len(sv) else None
    t_a = m.t_start
    if t_a is None:
        dur = finite(m.end.get("duration_ms"))
        t_a = m.t_end - dur / 1000.0 if dur is not None else m.t_end
    t_b = m.t_end if m.t_end is not None else (next_start if next_start is not None else t_last)
    t_b = t_a if t_b is None else t_b
    st, en = m.start, m.end
    out: dict = {
        "id": m.id, "stage": st.get("stage"), "status": m.status, "t_start": t_a, "t_end": m.t_end,
        "duration_ms": finite(en.get("duration_ms")) if en.get("duration_ms") is not None
        else (round((t_b - t_a) * 1000) if t_b is not None else None),
        "plan_ms": finite(st.get("plan_ms")), "pred_min_clearance_m": finite(st.get("pred_min_clearance_m")),
        "reason": en.get("reason") or None,
    }
    idx = sv.window(t_a, t_b) if len(sv) else np.zeros(0, int)
    out["frames"] = int(len(idx))
    q_goal = vec(st.get("q_goal_rad"), 8)
    q_start = vec(st.get("q_start_rad"), 8)
    target = vec(st.get("target_xyz"), 3)
    qi = idx[np.all(np.isfinite(sv.q[idx]), axis=1)] if len(idx) else idx
    if q_start is None and len(qi):
        q_start = sv.q[qi[0]]
    q_final = sv.q[qi[-1]] if len(qi) else None

    # accuracy
    acc: dict = {}
    if q_final is not None and q_goal is not None:
        e = np.degrees(q_final - q_goal)
        acc["joint_err_deg"] = [round(float(x), 3) for x in e]
        acc["joint_err_max_deg"] = _r(np.abs(e[:ARM]).max(), 3)
        acc["joint_err_max_joint"] = int(np.abs(e[:ARM]).argmax()) + 1
        acc["gripper_err_deg"] = _r(e[7], 3)
        if kin is not None:
            acc["tool_err_mm"] = _r(np.linalg.norm(kin.tool(q_final) - kin.tool(q_goal)) * 1000, 2)
    if q_final is not None and target is not None and kin is not None:
        acc["target_err_mm"] = _r(np.linalg.norm(kin.tool(q_final) - target) * 1000, 2)
    fe = vec(en.get("final_err_rad"))
    if fe is not None and len(fe) >= ARM:
        acc["logged_final_err_max_deg"] = _r(np.degrees(np.abs(fe[:ARM])).max(), 3)
    if len(idx):
        k = idx[-1]
        on = sv.f["torque"][k] >= 1
        err = step_distance(sv.f["pos"][k], sv.f["goal"][k])
        err = np.where(on & np.isfinite(err), err, np.nan)
        if np.isfinite(err).any():
            acc["goal_reg_err_max_steps"] = int(np.nanmax(err))
            acc["goal_reg_err_max_motor"] = int(np.nanargmax(err)) + 1
    out["accuracy"] = acc

    # clearance
    clr: dict = {"predicted_m": out["pred_min_clearance_m"]}
    if kin is not None and len(qi):
        z = np.array([kin.tool(sv.q[k])[2] for k in qi])
        kz = int(z.argmin())
        clr["tool_z_min_m"] = _r(z[kz], 4)
        clr["tool_z_min_t"] = float(sv.t[qi[kz]])
        if kin.body is not None:
            pick = np.unique(np.r_[np.linspace(0, len(qi) - 1, min(cfg.body_samples, len(qi))).round().astype(int), kz])
            best = min((kin.lowest_body(sv.q[qi[p]]) + (float(sv.t[qi[p]]),) for p in pick), key=lambda x: x[0])
            clr["body_z_min_m"], clr["body_link"], clr["body_z_min_t"] = _r(best[0], 4), best[1], best[2]
        p = clr["predicted_m"]
        act = clr.get("body_z_min_m", clr.get("tool_z_min_m"))
        if p is not None and act is not None:
            clr["actual_minus_predicted_mm"] = _r((act - p) * 1000, 1)
    out["clearance"] = clr

    # smoothness
    sm: dict = {}
    if len(qi) >= 3:
        tb = sv.timebase(qi)
        Q = sv.q[qi][:, :ARM]
        dt = float(np.median(np.diff(tb)))
        n = int(round(cfg.smooth_ms / 1000.0 / dt)) | 1 if dt > 0 else 1
        sm["smooth_frames"] = n
        V, A, J = (np.degrees(x) for x in derivatives(tb, Q, n))
        for name, X in (("vel", V), ("acc", A), ("jerk", J)):
            peak = np.abs(X).max(axis=0)
            sm[f"{name}_peak"] = _r(peak.max(), 1)
            sm[f"{name}_peak_joint"] = int(peak.argmax()) + 1
            sm[f"{name}_rms"] = _r(np.sqrt((X ** 2).mean()), 1)
        rev = reversals(V, cfg.reversal_dps)
        sm["reversals"] = int(rev.sum())
        sm["reversals_per_joint"] = rev.tolist()
        q_end = q_goal if q_goal is not None else Q[-1]
        q_end = q_end[:ARM] if len(q_end) > ARM else q_end
        q0 = q_start[:ARM]
        travel = np.degrees(np.abs(q_end - q0))
        moving = np.flatnonzero(travel > cfg.moving_deg)
        sm["moving_joints"] = (moving + 1).tolist()
        if len(moving) >= 1:
            tol = np.radians(np.maximum(0.5, 0.05 * travel))
            fin = settle_times(tb, Q, Q[-1], tol)  # settling on where it actually ended (sag-proof)
            ft = fin[moving] - tb[0]
            sm["settle_s_per_joint"] = {int(j + 1): _r(x, 3) for j, x in zip(moving, ft)}
            if len(moving) >= 2 and np.isfinite(ft).all():
                sm["arrival_spread_ms"] = _r((ft.max() - ft.min()) * 1000, 0)
                sm["arrival_first_last"] = [int(moving[ft.argmin()]) + 1, int(moving[ft.argmax()]) + 1]
        prog = np.flatnonzero(travel > max(cfg.progress_min_deg, cfg.moving_deg))
        if len(prog) >= 2:
            P = (Q[:, prog] - q0[prog]) / (q_end[prog] - q0[prog])
            spread = P.max(axis=1) - P.min(axis=1)
            sm["progress_spread_max"] = _r(spread.max(), 3)
            sm["progress_spread_t"] = float(tb[int(spread.argmax())])
        if q_goal is not None:
            dev = np.degrees(seg_distance(Q, q0, q_goal[:ARM]))
            sm["path_dev_deg"] = _r(dev.max(), 2)
    out["smoothness"] = sm

    # IK flip within the move: big joint change for a small tool move
    if q_goal is not None and q_start is not None:
        dq = np.degrees(np.abs(q_goal[:ARM] - q_start[:ARM]))
        flip = {"joint_change_deg": _r(dq.max(), 1), "joint": int(dq.argmax()) + 1}
        if kin is not None:
            dx = np.linalg.norm(kin.tool(q_goal) - kin.tool(q_start)) * 1000
            flip["tool_move_mm"] = _r(dx, 1)
            flip["flip"] = bool(dq.max() > cfg.flip_deg and dx < cfg.flip_mm)
        out["ik"] = flip

    # health in the window
    h: dict = {}
    if len(idx):
        volt = sv.f["volt"][idx]
        if np.isfinite(volt).any():
            vmin = float(np.nanmin(volt))
            rows, cols = np.nonzero(volt == vmin)
            h["volt_min"] = round(vmin, 2)
            h["volt_min_motors"] = sorted({int(c) + 1 for c in cols})
            h["volt_min_t"] = float(sv.t[idx[rows[0]]])
        temp = sv.f["temp"][idx]
        if np.isfinite(temp).any():
            h["temp_max"] = float(np.nanmax(temp))
            h["temp_max_motor"] = int(np.nanargmax(np.nanmax(temp, axis=0))) + 1
        stt = sv.f["status"][idx]
        flags = {}
        for c in range(8):
            vals = stt[:, c][np.isfinite(stt[:, c]) & (stt[:, c] != 0)]
            if len(vals):
                flags[c + 1] = sorted({f for v in vals for f in decode_status(v)})
        h["status_flags"] = flags
        g = np.diff(sv.t[idx]) * 1000 if len(idx) > 1 else np.zeros(0)
        h["frame_gap_max_ms"] = _r(g.max(), 1) if len(g) else None
        h["frame_gaps_over_ms"] = int((g > cfg.gap_ms).sum())
    h["torque_drops"] = [d for d in drops if t_a <= d["t"] <= t_b]
    h["collapse_candidates"] = sum(not d["commanded"] for d in h["torque_drops"])
    out["health"] = h

    # commands
    c_end = t_b + cfg.cmd_tail_s
    if next_start is not None:
        c_end = min(c_end, next_start)
    cmds = [r for r in sess.cmd if t_a <= r["t"] <= c_end]
    by: dict[str, int] = {}
    for r in cmds:
        key = ADDR_NAMES.get(r.get("address"), str(r.get("kind")) if r.get("address") is None else f"0x{r['address']:02x}")
        by[key] = by.get(key, 0) + 1
    out["commands"] = {"total": len(cmds), "by": by}
    return out


# -- per session -----------------------------------------------------------------------------------------------------

def flips_between(moves: list[dict], kin: Kinematics | None, cfg: Config) -> list[dict]:
    """Consecutive planned goals: joint change > flip_deg while the tool target moves < flip_mm."""
    out = []
    prev = None
    for m in moves:
        g = m.get("_q_goal")
        if g is None:
            continue
        if prev is not None:
            dq = np.degrees(np.abs(g[:ARM] - prev["_q_goal"][:ARM]))
            tp, tc = prev.get("_target"), m.get("_target")
            if tp is not None and tc is not None:
                dx, src = float(np.linalg.norm(tc - tp) * 1000), "target_xyz"
            elif kin is not None:
                dx, src = float(np.linalg.norm(kin.tool(g) - kin.tool(prev["_q_goal"])) * 1000), "fk"
            else:
                dx, src = None, None
            if dx is not None and dq.max() > cfg.flip_deg and dx < cfg.flip_mm:
                out.append({"from": prev["id"], "to": m["id"], "t": m["t_start"], "joint": int(dq.argmax()) + 1,
                            "joint_change_deg": _r(dq.max(), 1), "tool_move_mm": _r(dx, 1), "tool_source": src})
        prev = m
    return out


def analyze_session(sess: Session, kin: Kinematics | None, cfg: Config) -> dict:
    sv = servo_arrays(sess)
    drops = torque_drops(sess, sv)
    moves = pair_moves(sess.event)
    starts = [m.t_start for m in moves]
    res_moves = []
    for k, m in enumerate(moves):
        nxt = next((s for s in starts[k + 1:] if s is not None), None)
        r = analyze_move(m, sess, sv, drops, kin, cfg, nxt)
        r["_q_goal"] = vec(m.start.get("q_goal_rad"), 8)
        r["_target"] = vec(m.start.get("target_xyz"), 3)
        res_moves.append(r)
    flips = flips_between(res_moves, kin, cfg)
    for r in res_moves:
        r.pop("_q_goal")
        r.pop("_target")

    gaps = frame_gaps(sv)
    volt = sv.f["volt"]
    temp = sv.f["temp"]
    stt = sv.f["status"]
    status_occ: dict = {}
    for c in range(8):
        for k in np.flatnonzero(np.isfinite(stt[:, c]) & (stt[:, c] != 0)):
            for f in decode_status(stt[k, c]):
                o = status_occ.setdefault(c + 1, {}).setdefault(f, {"frames": 0, "first_t": float(sv.t[k])})
                o["frames"] += 1
                o["last_t"] = float(sv.t[k])
    vmins = {c + 1: _r(np.nanmin(volt[:, c]), 2) for c in range(8) if np.isfinite(volt[:, c]).any()}
    tmaxs = {c + 1: _r(np.nanmax(temp[:, c]), 1) for c in range(8) if np.isfinite(temp[:, c]).any()}
    gmin = min(vmins.values()) if vmins else None
    gmax = max(tmaxs.values()) if tmaxs else None
    comm_kinds: dict[str, int] = {}
    for r in sess.comm:
        comm_kinds[str(r.get("kind"))] = comm_kinds.get(str(r.get("kind")), 0) + 1
    plan = [m["plan_ms"] for m in res_moves if m["plan_ms"] is not None]
    t0 = sess.t0
    return {
        "file": sess.path,
        "t0": t0,
        "lines": sess.lines, "bad_lines": sess.bad_lines, "bad_examples": sess.bad_examples,
        "frames": len(sv), "q_source": sv.q_source,
        "duration_s": _r(sv.t[-1] - sv.t[0], 2) if len(sv) > 1 else 0.0,
        "moves": res_moves,
        "summary": summarize(res_moves),
        "ik_flips_between_moves": flips,
        "plan_ms": stats(plan),
        "volt_min": gmin, "volt_min_motors": sorted(i for i, v in vmins.items() if v == gmin), "volt_min_per_motor": vmins,
        "temp_max": gmax, "temp_max_motors": sorted(i for i, v in tmaxs.items() if v == gmax), "temp_max_per_motor": tmaxs,
        "status_flags": status_occ,
        "torque_drops": drops,
        "collapse_candidates": [d for d in drops if not d["commanded"]],
        "frame_gaps": {"n": int(len(gaps)), "max_ms": _r(gaps.max(), 1) if len(gaps) else None,
                       "p99_ms": _r(percentile(gaps, 99), 1), f"over_{cfg.gap_ms:g}ms": int((gaps > cfg.gap_ms).sum()),
                       "comm_records": comm_kinds,
                       "comm_gap_max_ms": _r(max((finite(r.get("gap_ms")) or 0 for r in sess.comm
                                                  if r.get("kind") == "frame_gap"), default=None), 1)},
        "_gaps": gaps,
        "failed_reads": {c + 1: n for c in range(8)
                         if (n := int(sum((not sv.present[k, c]) or sv.err[k, c] is not None for k in range(len(sv)))))},
        "commands_total": len(sess.cmd),
        "commands_other_bus_dropped": sess.cmd_other_bus,
    }


def stats(x) -> dict:
    x = [v for v in x if v is not None]
    if not x:
        return {"n": 0}
    a = np.asarray(x, float)
    return {"n": len(a), "mean": _r(a.mean(), 1), "p50": _r(np.percentile(a, 50), 1),
            "p95": _r(np.percentile(a, 95), 1), "max": _r(a.max(), 1)}


def summarize(moves: list[dict]) -> dict:
    n = len(moves)
    reached = sum(m["status"] == "reached" for m in moves)
    by: dict[str, int] = {}
    for m in moves:
        by[m["status"]] = by.get(m["status"], 0) + 1

    def col(path):
        out = []
        for m in moves:
            v = m
            for p in path:
                v = v.get(p) if isinstance(v, dict) else None
            if finite(v) is not None:
                out.append(float(v))
        return out

    jerr, terr = col(("accuracy", "joint_err_max_deg")), col(("accuracy", "tool_err_mm"))
    spread = col(("smoothness", "arrival_spread_ms"))
    prog = col(("smoothness", "progress_spread_max"))
    return {
        "moves": n, "reached": reached, "success_rate": _r(reached / n, 3) if n else None, "status": by,
        "joint_err_max_deg": stats(jerr), "tool_err_mm": stats(terr),
        "pred_clearance_min_m": _r(min(col(("clearance", "predicted_m")), default=math.nan), 4),
        "tool_z_min_m": _r(min(col(("clearance", "tool_z_min_m")), default=math.nan), 4),
        "body_z_min_m": _r(min(col(("clearance", "body_z_min_m")), default=math.nan), 4),
        "arrival_spread_ms_max": _r(max(spread, default=math.nan), 0),
        "progress_spread_max": _r(max(prog, default=math.nan), 3),
        "reversals": int(sum(col(("smoothness", "reversals")))),
        "jerk_peak_max": _r(max(col(("smoothness", "jerk_peak")), default=math.nan), 1),
        "ik_flips_within_moves": sum(bool(m.get("ik", {}).get("flip")) for m in moves),
        "commands_per_move": _r(np.mean([m["commands"]["total"] for m in moves]), 1) if n else None,
    }


def analyze(paths, cfg: Config | None = None, *, fk: bool = True, body: bool = True) -> dict:
    cfg = cfg or Config()
    kin, kin_note = None, None
    if fk:
        try:
            kin = Kinematics(body=body)
        except Exception as e:  # noqa: BLE001 - placo/elrobot_ik missing: run without FK
            kin_note = f"no FK ({type(e).__name__}: {e}); tool/body metrics skipped"
    sessions = [analyze_session(read_session(p), kin, cfg) for p in paths]
    all_moves = [m for s in sessions for m in s["moves"]]
    gaps = np.concatenate([s.pop("_gaps") for s in sessions]) if sessions else np.zeros(0)
    vm = [(s["volt_min"], s["file"], s["volt_min_motors"]) for s in sessions if s["volt_min"] is not None]
    tm = [(s["temp_max"], s["file"], s["temp_max_motors"]) for s in sessions if s["temp_max"] is not None]
    overall = summarize(all_moves)
    overall.update({
        "sessions": len(sessions),
        "bad_lines": sum(s["bad_lines"] for s in sessions),
        "plan_ms": stats([m["plan_ms"] for m in all_moves]),
        "volt_min": min(vm)[0] if vm else None, "volt_min_where": [[f, ms] for v, f, ms in vm if v == min(vm)[0]] if vm else [],
        "temp_max": max(tm)[0] if tm else None, "temp_max_where": [[f, ms] for v, f, ms in tm if v == max(tm)[0]] if tm else [],
        "status_flag_frames": sum(o["frames"] for s in sessions for fl in s["status_flags"].values() for o in fl.values()),
        "collapse_candidates": [{**d, "file": s["file"]} for s in sessions for d in s["collapse_candidates"]],
        "ik_flips_between_moves": [{**f, "file": s["file"]} for s in sessions for f in s["ik_flips_between_moves"]],
        "frame_gaps": {"n": int(len(gaps)), "max_ms": _r(gaps.max(), 1) if len(gaps) else None,
                       "p99_ms": _r(percentile(gaps, 99), 1), f"over_{cfg.gap_ms:g}ms": int((gaps > cfg.gap_ms).sum())},
    })
    return jsonable({"offline": True, "config": vars(cfg), "fk": kin is not None, "fk_note": kin_note,
                     "overall": overall, "sessions": sessions})


# -- report ------------------------------------------------------------------------------------------------------------

def _f(x, fmt="{:.1f}", none="-"):
    return none if x is None else fmt.format(x)


def report(res: dict, out=print, moves: bool = True) -> None:
    out("motion bench (offline, from telemetry files)" + ("" if res["fk"] else f"  [{res['fk_note']}]"))
    for s in res["sessions"]:
        t0 = s["t0"] or 0.0
        out(f"\n== {s['file']}  frames {s['frames']}  {s['duration_s']} s  q from {s['q_source']}"
            + (f"  bad lines {s['bad_lines']}" if s["bad_lines"] else ""))
        if moves and s["moves"]:
            out(f"  {'move':<12}{'t+s':>7} {'status':<10}{'ms':>6}{'plan':>6}{'jerr°':>7}{'tool mm':>8}"
                f"{'pred mm':>8}{'tool z':>7}{'body z':>7} {'body link':<20}{'spread':>7}{'prog':>6}{'dev°':>6}"
                f"{'rev':>4}{'jerk':>8}{'Vmin':>6}{'Tmax':>5}{'cmds':>5} flags")
            for m in s["moves"]:
                a, c, sm, h = m["accuracy"], m["clearance"], m["smoothness"], m["health"]
                mm = lambda v: None if v is None else v * 1000  # noqa: E731
                flags = ",".join(f"m{k}:{'/'.join(v)}" for k, v in h.get("status_flags", {}).items())
                if h.get("collapse_candidates"):
                    flags += f" COLLAPSE?x{h['collapse_candidates']}"
                if m.get("ik", {}).get("flip"):
                    flags += " IK-FLIP"
                out(f"  {m['id'][:12]:<12}{_f(m['t_start'] - t0, '{:7.2f}'):>7} {m['status'][:10]:<10}"
                    f"{_f(m['duration_ms'], '{:.0f}'):>6}{_f(m['plan_ms'], '{:.0f}'):>6}"
                    f"{_f(a.get('joint_err_max_deg'), '{:.2f}'):>7}{_f(a.get('tool_err_mm')):>8}"
                    f"{_f(mm(c.get('predicted_m'))):>8}{_f(mm(c.get('tool_z_min_m')), '{:.0f}'):>7}"
                    f"{_f(mm(c.get('body_z_min_m')), '{:.0f}'):>7} {(c.get('body_link') or '-')[:20]:<20}"
                    f"{_f(sm.get('arrival_spread_ms'), '{:.0f}'):>7}{_f(sm.get('progress_spread_max'), '{:.2f}'):>6}"
                    f"{_f(sm.get('path_dev_deg')):>6}{sm.get('reversals', '-'):>4}{_f(sm.get('jerk_peak'), '{:.0f}'):>8}"
                    f"{_f(h.get('volt_min')):>6}{_f(h.get('temp_max'), '{:.0f}'):>5}{m['commands']['total']:>5} {flags}")
        su = s["summary"]
        out(f"  moves {su['moves']}  reached {su['reached']}  success {_f(su['success_rate'], '{:.0%}')}  status {su['status']}")
        out(f"  plan_ms {s['plan_ms']}")
        out(f"  Vmin {s['volt_min']} V (motors {s['volt_min_motors']})  Tmax {s['temp_max']} C (motors {s['temp_max_motors']})")
        fg = s["frame_gaps"]
        out(f"  frame gaps: max {fg['max_ms']} ms  p99 {fg['p99_ms']} ms  >{res['config']['gap_ms']:g} ms: "
            f"{fg[next(k for k in fg if k.startswith('over_'))]}  comm records {fg['comm_records']}"
            + (f"  failed reads per motor {s['failed_reads']}" if s["failed_reads"] else ""))
        for i, fl in s["status_flags"].items():
            out(f"  status motor {i}: " + ", ".join(f"{f} x{o['frames']} at t+{o['first_t'] - t0:.2f}s" for f, o in fl.items()))
        for d in s["torque_drops"]:
            tag = "commanded" if d["commanded"] else ("COLLAPSE candidate" if d["cmd_stream"] else
                                                      "COLLAPSE candidate (no cmd stream in log)")
            out(f"  torque off motor {d['motor']} at t+{d['t'] - t0:.2f}s ({tag}; held {d['held_s']} s; "
                f"sag {_f(d['sag_deg_1s'])} deg in 1 s)")
        for f in s["ik_flips_between_moves"]:
            out(f"  IK flip {f['from']} -> {f['to']}: J{f['joint']} {f['joint_change_deg']} deg for {f['tool_move_mm']} mm "
                f"({f['tool_source']})")
    o = res["overall"]
    out(f"\n== overall ({o['sessions']} session(s))")
    out(f"  moves {o['moves']}  reached {o['reached']}  success {_f(o['success_rate'], '{:.0%}')}  status {o['status']}")
    out(f"  final joint err max deg {o['joint_err_max_deg']}  tool err mm {o['tool_err_mm']}")
    out(f"  min clearance: predicted {o['pred_clearance_min_m']} m  tool z {o['tool_z_min_m']} m  body {o['body_z_min_m']} m")
    out(f"  arrival spread max {o['arrival_spread_ms_max']} ms  progress spread max {o['progress_spread_max']}  "
        f"reversals {o['reversals']}  jerk peak {o['jerk_peak_max']} deg/s^3")
    out(f"  IK flips: within moves {o['ik_flips_within_moves']}  between moves {len(o['ik_flips_between_moves'])}")
    out(f"  plan_ms {o['plan_ms']}  commands/move {o['commands_per_move']}")
    out(f"  Vmin {o['volt_min']} V {o['volt_min_where']}  Tmax {o['temp_max']} C  status-flag frames {o['status_flag_frames']}")
    out(f"  collapse candidates {len(o['collapse_candidates'])}  frame gaps {o['frame_gaps']}  bad lines {o['bad_lines']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="telemetry .jsonl files (one session each)")
    p.add_argument("--json", dest="json_out", help="also write the full result as JSON here")
    p.add_argument("--no-fk", action="store_true", help="skip FK (tool error, clearance, FK flip check)")
    p.add_argument("--no-body", action="store_true", help="skip the collision-mesh clearance (faster)")
    p.add_argument("--quiet", action="store_true", help="no per-move table")
    for k, v in vars(Config()).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = p.parse_args(argv)
    cfg = Config(**{k: getattr(a, k) for k in vars(Config())})
    missing = [f for f in a.files if not Path(f).is_file()]
    if missing:
        p.error(f"not found: {missing}")
    res = analyze(a.files, cfg, fk=not a.no_fk, body=not a.no_body)
    report(res, moves=not a.quiet)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1, allow_nan=False))
        print(f"\nJSON -> {a.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
