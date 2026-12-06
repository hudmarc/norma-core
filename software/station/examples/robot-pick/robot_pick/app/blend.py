"""Blended pick motion (operator 2026-12-06: "quick and smooth: step 1, step 2, step 3, no stopping in between").

run() takes the SAME moves the pick already makes (SafeArm.move_to / move_to_joints, scene.go_view, ...), plans
them in the twin from the arm's joints, and drives the real arm through every goal the twin reached as ONE
continuous motion (SafeArm.run_blended: each segment checked like a single move, then POST /goals without
waiting, the next goal sent when the lead joint is motion.blend_at of the way). With config motion.blend false
(default) run() runs the moves on the arm one by one, exactly as before.

Config (all optional):
  motion.blend                    false | true
  motion.transit_speed_fraction   lead-joint speed of transit moves (default: safety.speed_fraction)
  motion.accel                    servo Acc register of the lead joint (default 10, as every move so far)
  motion.blend_at                 send the next goal at this fraction of the current segment (default 0.85)
  motion.sync                     true: joint speeds scaled so all arrive together (straight joint line); false:
                                  every joint at the lead speed (the equal-speed path, as move-to with sync off)
A move given as (fn, fraction) keeps its own slower fraction (carry, drop, hover/descent speed).
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

SPEED_MAX = 1500  # arm API clamp (steps/s), as arm/safety.py


def enabled(cfg: dict) -> bool:
    return bool((cfg.get("motion") or {}).get("blend", False))


def transit_fraction(cfg: dict) -> float:
    m = cfg.get("motion") or {}
    return float(m.get("transit_speed_fraction", cfg["safety"].get("speed_fraction", 0.2)))


def _split(item, default):
    return item if isinstance(item, tuple) else (item, default)


def run(cfg: dict, safe, label: str, moves: list, *, fraction: float | None = None) -> dict:
    """The moves (each fn(arm) -> result dict, arm = a SafeArm: the real one or the twin; or (fn, fraction)) as
    ONE motion. fraction: lead-joint speed as a fraction of the API maximum for moves without their own
    (default motion.transit_speed_fraction). Blending off: each move runs on the arm in turn (under scene._slow
    when it has a fraction), as before."""
    from robot_pick.app import scene

    if not enabled(cfg):
        r: dict = {"ok": True, "status": "already there"}
        for item in moves:
            fn, frac = _split(item, fraction)
            r = scene._slow(safe, lambda: fn(safe), frac) if frac is not None else fn(safe)
            if not r.get("ok"):
                return r
        return r
    m = cfg.get("motion") or {}
    base = transit_fraction(cfg)
    sim = scene._sim(cfg)
    sim.arm.q = np.asarray(safe.arm.state().q, float).copy()
    sim._motion_goal = getattr(safe, "_motion_goal", None)  # IK seed, where the move helpers use one
    qs, names, speeds, grippers = [], [], [], []
    r = {"ok": True, "status": "already there"}
    for item in moves:
        fn, frac = _split(item, fraction)
        # a given fraction is capped at the arm's speed, as scene._slow does; transit moves use `base`
        v = base * SPEED_MAX if frac is None else min(float(frac) * SPEED_MAX, safe.speed)
        seq = sim._path_seq
        with contextlib.redirect_stdout(io.StringIO()):
            r = fn(sim)
        if not r.get("ok"):
            return {**r, "status": f"{r.get('status')} (planning '{label}' in the twin)"}
        for p in sim.paths:
            if p["id"] > seq and p["status"] == "reached":
                qs.append(np.asarray(p["goal"]["joints_rad"], float))
                names.append(f"{label}: {p['label']}")
                speeds.append(max(100, min(SPEED_MAX, int(round(v)))))
                grippers.append(p.get("gripper"))  # a move that also opens/closes the jaws (move_to(..., gripper=))
    if not qs:
        return r
    out = safe.run_blended([q[:7] for q in qs], labels=names, speed=speeds, accel=int(m.get("accel", 10)),
                           blend_at=float(m.get("blend_at", 0.85)), grippers=grippers, sync=bool(m.get("sync", True)))
    if out.get("ok"):
        safe._motion_goal = qs[-1].copy()  # the next IK seed, where the move helpers use one
    return out
