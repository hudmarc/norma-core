"""Calibrated stereo pipeline: raw pair -> rectified left image, depth (m), K. Plus the metric check."""
from __future__ import annotations

import time

import cv2
import numpy as np

from robot_pick.perception.depth import depth_from_disparity, make_model
from robot_pick.perception.depth_correction import load_for
from robot_pick.perception.stereo_calib import Rectifier


class StereoDepth:
    def __init__(self, cfg: dict, *, correction: bool = True):
        """correction: apply the robot's depth_correction.npz if it has one (perception/depth_correction.py);
        depth-calib-capture measures without it."""
        d = cfg["depth"]
        self.rect = Rectifier.load()
        self.model = make_model(d)
        self.correction, note = load_for(d, self.rect.fingerprint, self.rect.size) if correction else (None, None)
        if note:
            print(f"  note: {note}")
        self.timings: dict[str, float] = {}
        self.last_raw_disp: np.ndarray | None = None

    def compute(self, raw_a: np.ndarray, raw_b: np.ndarray):
        """Raw frames in config order -> (rectified left BGR, depth m, K 3x3)."""
        t0 = time.perf_counter()
        L, R = self.rect.rectify(raw_a, raw_b)
        t1 = time.perf_counter()
        disp = self.model.disparity(L, R)
        t2 = time.perf_counter()
        self.last_raw_disp = disp  # before the depth correction
        if self.correction is not None:
            disp = self.correction.apply(disp)
        depth = depth_from_disparity(disp, self.rect.K[0, 0], self.rect.baseline_m)
        self.timings = {"rectify_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000}
        self.last_right = R  # rectified right image: same K, camera at +baseline along x of the left one
        return L, depth, self.rect.K


def board_depth_error(L_rect: np.ndarray, depth: np.ndarray, K: np.ndarray, spec, square_mm: float | None = None,
                      win: int = 3):
    """Compare stereo depth with the ChArUco board's true geometry (solvePnP on the rectified left image)
    at every corner it shows. spec: hand_eye.BoardSpec; square_mm overrides its square size. Returns a
    dict with the board distance and errors in mm, or None when too little of the board is seen."""
    from robot_pick.perception.hand_eye import board_points, detect

    d = detect(L_rect, spec)
    if d is None:
        return None
    obj = board_points(d.squares, square_mm or spec.square_mm, d.ids, d.legacy, spec.dictionary)
    ok, rvec, tvec = cv2.solvePnP(obj, d.corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, d.corners, K, None, rvec, tvec)
    Rb = cv2.Rodrigues(rvec)[0]
    z_true = (obj @ Rb.T + tvec.reshape(1, 3))[:, 2]
    z_meas = []
    for u, v in d.corners:
        u, v = int(round(u)), int(round(v))
        patch = depth[max(v - win, 0): v + win + 1, max(u - win, 0): u + win + 1]
        z_meas.append(np.nanmedian(patch) if np.isfinite(patch).any() else np.nan)
    err = (np.array(z_meas) - z_true) * 1000
    good = np.isfinite(err)
    if not good.any():
        return None
    return {"board_distance_mm": float(z_true.mean() * 1000), "corners": int(good.sum()),
            "median_err_mm": float(np.median(err[good])), "mean_abs_err_mm": float(np.mean(np.abs(err[good]))),
            "p90_abs_err_mm": float(np.percentile(np.abs(err[good]), 90))}
