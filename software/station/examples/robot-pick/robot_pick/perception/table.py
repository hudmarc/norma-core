"""The table plane, found in each look's depth, and the camera pose aligned to it.

The camera pose (arm FK x hand-eye calibration) puts the table at z = 0 only as well as both are right.
On elrobot-7v4 they are not (the hand is mounted 90 deg off on joint 5, and the hand-eye file is the
old robot's): the table came out tilted and centimetres off, so objects read as "sunk into the table"
and the jaw-height cap sat under it. The depth sees the table directly. So every look fits the
dominant near-horizontal plane in the depth (RANSAC, away from the detections and the jaws) and
corrects the camera pose with the smallest turn and lift that put that plane at z = 0, level. Heights
above the table are then measured against the table the depth actually sees.

The turn is about the camera itself: its x, y from the arm model are kept (the arm's position up to
the wrist is roughly right; what is wrong is where the hand points). Turning about the table instead
swung the camera 8-10 cm sideways on elrobot-7v4 (2026-12-06: 18.7 deg, 6.8 cm off). What the table
cannot show, a turn about the vertical and a sideways offset, stays as wrong as the hand-eye.

config table: align (true), max_tilt_deg, max_shift_m (camera height change): a fit that wants more
than that is not used (too little table in view, or something big in the way), and the look says so.
"""
from __future__ import annotations

import math

import numpy as np


def _points(depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray, stride: int, ignore, boxes) -> np.ndarray:
    H, W = depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0.02) & (z < 1.0)
    if ignore is not None:
        ok &= ~ignore[v, u]
    for x0, y0, x1, y1 in boxes:  # objects are not table
        ok &= ~((u >= x0) & (u <= x1) & (v >= y0) & (v <= y1))
    u, v, z = u[ok], v[ok], z[ok]
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    return X @ T_bc[:3, :3].T + T_bc[:3, 3]


def fit_table(depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray, *, ignore=None, boxes=(), stride: int = 8,
              thresh_m: float = 0.006, iters: int = 200, max_tilt_deg: float = 35.0, seed: int = 0) -> dict | None:
    """The table plane in BASE (by T_bc): {normal (up), offset d (n . p + d = 0), inlier_frac, centre,
    tilt_deg}. RANSAC over depth points; only planes within max_tilt_deg of horizontal count, and of
    those the one with the most points. None when there is too little depth."""
    P = _points(depth, K, T_bc, stride, ignore, boxes)
    if len(P) < 200:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    cos_max = math.cos(math.radians(max_tilt_deg))
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm * (1 if n[2] >= 0 else -1)
        if n[2] < cos_max:
            continue
        inl = np.abs(P @ n - n @ a) < thresh_m
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < 100:
        return None
    Q = P[best]  # refine: least squares plane through the inliers
    centre = Q.mean(0)
    n = np.linalg.svd(Q - centre, full_matrices=False)[2][-1]
    n = n if n[2] >= 0 else -n
    return {"normal": n, "d": float(-n @ centre), "inlier_frac": best_n / len(P), "centre": centre,
            "tilt_deg": math.degrees(math.acos(min(1.0, float(n[2])))), "points": len(P)}


def _rotation_onto_z(n: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector n to +z."""
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, z)
    s, c = np.linalg.norm(axis), float(n @ z)
    if s < 1e-12:
        return np.eye(3)
    k = axis / s
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * Kx + (1 - c) * Kx @ Kx


def table_fix(plane: dict, pivot: np.ndarray | None = None) -> np.ndarray:
    """4x4 BASE->BASE correction putting the plane at z = 0, level: turned about `pivot` (the camera
    position: it keeps its x, y), default the plane's centre, then lowered/raised."""
    R = _rotation_onto_z(plane["normal"])
    c = plane["centre"] - plane["normal"] * (plane["normal"] @ plane["centre"] + plane["d"])  # on the plane
    p = c if pivot is None else np.asarray(pivot, float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - R @ p  # turn about p
    T[2, 3] -= (T[:3, :3] @ c + T[:3, 3])[2]  # the (now level) plane through c goes to z = 0
    return T


def align_camera(depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray, cfg: dict, *, ignore=None,
                 boxes=()) -> tuple[np.ndarray, np.ndarray, dict]:
    """(camera pose aligned to the table, the BASE correction applied (identity if none), info for the
    log). cfg: config.yaml (its `table` section)."""
    t = cfg.get("table") or {}
    eye = np.eye(4)
    if not t.get("align", True):
        return T_bc, eye, {"applied": False, "why": "config table.align is false"}
    plane = fit_table(depth, K, T_bc, ignore=ignore, boxes=boxes, thresh_m=t.get("inlier_m", 0.006))
    if plane is None:
        return T_bc, eye, {"applied": False, "why": "too little table in the depth"}
    F = table_fix(plane, pivot=T_bc[:3, 3])
    shift = float(F[2, 3] + (F[2, :3] - [0, 0, 1]) @ T_bc[:3, 3])  # how much the camera goes up (+) or down
    info = {"tilt_deg": round(plane["tilt_deg"], 1), "height_cm": round(-shift * 100, 1),
            "camera_moved_cm": round(shift * 100, 1), "inlier_frac": round(plane["inlier_frac"], 2)}
    if plane["inlier_frac"] < t.get("min_inlier_frac", 0.25):
        return T_bc, eye, {**info, "applied": False, "why": f"only {plane['inlier_frac'] * 100:.0f} % of the depth is one plane"}
    if plane["tilt_deg"] > t.get("max_tilt_deg", 30.0) or abs(shift) > t.get("max_shift_m", 0.12):
        return T_bc, eye, {**info, "applied": False, "why": "the plane is too far from where the arm model puts the table"}
    return F @ T_bc, F, {**info, "applied": True}
