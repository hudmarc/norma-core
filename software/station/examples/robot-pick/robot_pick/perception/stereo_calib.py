"""Stereo calibration of the two gripper cameras with a checkerboard, and rectification.

    robot_pick calib-board              write calib/board.png (print at 100 %, measure a square)
    robot_pick calib-capture            live view http://localhost:8070, saves still, two-view board pairs
    robot_pick calib-solve --square-mm 25
                                        intrinsics + stereo pose + rectification -> calib/stereo.npz

Conventions (OpenCV): a camera frame has X right, Y down, Z forward (out of the lens). R, T map points
from the left camera's frame to the right camera's: X_r = R X_l + T, so a proper pair has T[0] < 0.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from robot_pick import ROOT

CALIB_DIR = ROOT / "calib"
PAIRS_DIR = CALIB_DIR / "pairs"
STEREO_FILE = CALIB_DIR / "stereo.npz"
PATTERN = (9, 6)  # inner corners (columns, rows) = 10 x 7 squares
SB_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


# -- board ---------------------------------------------------------------------------------------

def write_board(path: Path = CALIB_DIR / "board.png", square_mm: float = 25.0, dpi: int = 300) -> Path:
    """A 10 x 7 checkerboard with a white margin, sized for A4 landscape at the given dpi."""
    px = int(round(square_mm / 25.4 * dpi))
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    margin = px
    img = np.full((rows * px + 2 * margin, cols * px + 2 * margin), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[margin + r * px: margin + (r + 1) * px, margin + c * px: margin + (c + 1) * px] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


# -- detection -----------------------------------------------------------------------------------

def find_corners(img_bgr: np.ndarray, scale: float = 1.0) -> np.ndarray | None:
    """Checkerboard corners (N, 2) in full-resolution pixels, or None. scale < 1 detects on a
    smaller copy (fast, for the live view)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, corners = cv2.findChessboardCornersSB(small, PATTERN, SB_FLAGS)
    if not ok:
        return None
    return corners.reshape(-1, 2) / scale


# -- capture -------------------------------------------------------------------------------------

def capture(cam, port: int = 8070, target: int = 25, still_px: float = 2.0, min_move: float = 0.06) -> int:
    """Live two-view page; auto-saves a pair when both views see the board, it has been still for
    ~0.5 s and it differs from every saved pose (centre moved > min_move of the width, or tilted)."""
    from robot_pick.app.web import LatestImageServer

    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    saved = sorted(PAIRS_DIR.glob("*_L.png"))
    poses: list[np.ndarray] = []  # (cx, cy, size, tilt) of saved boards, left view, normalised
    server = LatestImageServer(port, title="stereo calibration")
    print(f"live view: http://localhost:{port}   saving to {PAIRS_DIR}   ({len(saved)} pairs already)  Ctrl+C stops")
    prev, still_since = None, None
    n = len(saved)
    try:
        while n < target:
            L, R, _ = cam.read()
            cl, cr = find_corners(L, 0.5), find_corners(R, 0.5)
            msg, colour = "show the whole board to both cameras", (0, 0, 255)
            if cl is not None and cr is not None:
                moved = np.inf if prev is None else float(np.abs(cl - prev).max())
                prev = cl
                still_since = (still_since or time.time()) if moved < still_px * 2 else None
                w = L.shape[1]
                d = cl[-1] - cl[0]
                pose = np.array([cl[:, 0].mean() / w, cl[:, 1].mean() / w, np.linalg.norm(d) / w,
                                 np.arctan2(d[1], d[0])])
                new = all(np.linalg.norm(pose[:3] - p[:3]) > min_move or abs(pose[3] - p[3]) > 0.25 for p in poses)
                if not new:
                    msg, colour = "move/tilt the board to a new spot", (0, 165, 255)
                elif still_since is None or time.time() - still_since < 0.5:
                    msg, colour = "hold still...", (0, 255, 255)
                else:
                    fl, fr = find_corners(L), find_corners(R)  # full-res for accuracy
                    if fl is not None and fr is not None:
                        cv2.imwrite(str(PAIRS_DIR / f"{n:02d}_L.png"), L)
                        cv2.imwrite(str(PAIRS_DIR / f"{n:02d}_R.png"), R)
                        poses.append(pose)
                        n += 1
                        print(f"saved pair {n}/{target}")
                        msg, colour = f"saved {n}/{target}", (0, 255, 0)
                    still_since = None
            else:
                prev, still_since = None, None
            views = []
            for img, c in ((L, cl), (R, cr)):
                v = img.copy()
                if c is not None:
                    cv2.drawChessboardCorners(v, PATTERN, c.reshape(-1, 1, 2).astype(np.float32), True)
                views.append(cv2.resize(v, (960, 540)))
            view = np.hstack(views)
            cv2.putText(view, f"{msg}   [{n}/{target}]  left | right", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
            server.update(view)
    except KeyboardInterrupt:
        pass
    return n


# -- solve ---------------------------------------------------------------------------------------

def solve(square_mm: float, rational: bool = False, pairs_dir: Path = PAIRS_DIR, out: Path = STEREO_FILE) -> dict:
    """Calibrate from the pairs in pairs_dir, save out (.npz), return the numbers."""
    files = sorted(pairs_dir.glob("*_L.png"))
    if len(files) < 8:
        raise SystemExit(f"only {len(files)} pairs in {pairs_dir}: capture at least 8 (15-25 is better)")
    obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square_mm / 1000.0  # metres
    objs, pl, pr, size = [], [], [], None
    for f in files:
        L, R = cv2.imread(str(f)), cv2.imread(str(f).replace("_L.png", "_R.png"))
        cl, cr = find_corners(L), find_corners(R)
        if cl is None or cr is None:
            print(f"skip {f.name}: board not found at full resolution")
            continue
        size = L.shape[1], L.shape[0]
        objs.append(obj)
        pl.append(cl.astype(np.float32).reshape(-1, 1, 2))
        pr.append(cr.astype(np.float32).reshape(-1, 1, 2))
    flags = cv2.CALIB_RATIONAL_MODEL if rational else 0
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(objs, pl, size, None, None, flags=flags)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(objs, pr, size, None, None, flags=flags)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms_s, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(objs, pl, pr, K1, D1, K2, D2, size,
                                                            flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    swapped = bool(T[0, 0] > 0)
    if swapped:  # the camera called "left" is on the right: swap roles
        K1, D1, K2, D2, pl, pr = K2, D2, K1, D1, pr, pl
        R, T = R.T, -R.T @ T
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, alpha=0)
    # check: after rectification, matching corners must lie on the same row
    dy = []
    for a, b in zip(pl, pr):
        ra = cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)
        rb = cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy.append(np.abs(ra[:, 1] - rb[:, 1]))
    dy = np.concatenate(dy)
    angle = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
    result = {
        "pairs_used": len(objs), "image_size": list(size), "rational_model": rational,
        "rms_px": {"left": round(rms_l, 3), "right": round(rms_r, 3), "stereo": round(rms_s, 3)},
        "baseline_mm": round(float(np.linalg.norm(T)) * 1000, 2),
        "angle_between_cameras_deg": round(angle, 2),
        "rectified_fx_px": round(float(P1[0, 0]), 1),
        "epipolar_row_error_px": {"mean": round(float(dy.mean()), 3), "max": round(float(dy.max()), 3)},
        "left_right_swapped": swapped,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             size=np.array(size), swapped=swapped, meta=json.dumps(result))
    return result


# -- rectification -------------------------------------------------------------------------------

@dataclass
class Rectifier:
    """Undistort + rectify a raw pair. Rectified left camera: K = P1[:, :3], baseline in metres."""

    maps: tuple
    P1: np.ndarray
    baseline_m: float
    swapped: bool
    size: tuple[int, int]
    R1: np.ndarray  # rotation raw-left-camera -> rectified-left-camera

    @classmethod
    def load(cls, path: Path = STEREO_FILE) -> "Rectifier":
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run calib-capture and calib-solve first")
        z = np.load(path)
        size = tuple(int(v) for v in z["size"])
        m1 = cv2.initUndistortRectifyMap(z["K1"], z["D1"], z["R1"], z["P1"], size, cv2.CV_16SC2)
        m2 = cv2.initUndistortRectifyMap(z["K2"], z["D2"], z["R2"], z["P2"], size, cv2.CV_16SC2)
        baseline = float(-z["P2"][0, 3] / z["P2"][0, 0])
        return cls((m1, m2), z["P1"], baseline, bool(z["swapped"]), size, z["R1"])

    @property
    def K(self) -> np.ndarray:
        return self.P1[:, :3]

    def rectify(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw frames in config order (left index, right index) -> rectified (left, right)."""
        left, right = (b, a) if self.swapped else (a, b)
        (m1a, m1b), (m2a, m2b) = self.maps
        return (cv2.remap(left, m1a, m1b, cv2.INTER_LINEAR), cv2.remap(right, m2a, m2b, cv2.INTER_LINEAR))
