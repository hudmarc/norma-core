"""Eye-in-hand calibration: where the (rectified left) camera sits on the tool.

The checkerboard lies flat on the table, still. The arm visits poses around `view`; at each we
record the tool pose from the encoders (T_base_tool) and the board corners in the rectified left
image. OpenCV's robot-world/hand-eye solver then gives both T_tool_cam (camera in the tool frame)
and T_base_board (board on the table). Quality numbers:
  - spread: every view maps the board corners into BASE through its own chain; RMS distance of
    those points from their mean over all views, in mm (how consistent the chain is)
  - board_height_mm: the board plane's height above the table (should be ~0 to +2 mm: paper/card)

Camera pose in BASE at any time: T_base_cam = T_base_tool(from GET /arms) @ T_tool_cam.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from robot_pick import ROOT
from robot_pick.kin.urdf_model import make_T, rot_rpy
from robot_pick.perception.stereo_calib import PATTERN, find_corners

HAND_EYE_FILE = ROOT / "calib" / "hand_eye.npz"
SAMPLES_DIR = ROOT / "calib" / "hand_eye_samples"


def board_points(square_mm: float) -> np.ndarray:
    obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float64)
    obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square_mm / 1000.0
    return obj


def capture_poses(center=(0.13, 0.0), z: float = 0.07, yaw: float = 0.0) -> list[tuple[str, np.ndarray]]:
    """~12 tool poses around `center`, gripper down with the jaws at `yaw` (rad): shifts, yaw turns
    and the tilts the arm can reach there (sideways +-15 deg, backwards 15 deg; forwards runs
    joint 6 into its limit). Shifts and tilts are along BASE axes, so they do not depend on yaw."""
    cx, cy = center
    down = rot_rpy(-math.pi / 2, 0, yaw)
    out = []
    for name, dx, dy, dz, tilt_x, tilt_y, yaw in [
        ("centre", 0, 0, 0, 0, 0, 0),
        ("yaw+25", 0, 0, 0, 0, 0, 25), ("yaw-25", 0, 0, 0, 0, 0, -25),
        ("left", 0, 0.03, 0, 0, 0, 0), ("right", 0, -0.03, 0, 0, 0, 0),
        ("near", -0.02, 0, 0.01, 0, 0, 0), ("far", 0.02, 0, 0, 0, 0, 0),
        ("lean-left", 0, 0.02, 0, -15, 0, 0), ("lean-right", 0, -0.02, 0, 15, 0, 0),
        ("lean-back", 0.01, 0, 0, 0, -15, 0),
        ("lean-back-left", 0, 0.02, 0, -12, -12, 10), ("lean-back-right", 0, -0.02, 0, 12, -12, -10),
    ]:
        R = rot_rpy(math.radians(tilt_x), math.radians(tilt_y), math.radians(yaw)) @ down
        out.append((name, make_T(R, [cx + dx, cy + dy, z + dz])))
    return out


def solve(samples: list[tuple[np.ndarray, np.ndarray]], K: np.ndarray, square_mm: float) -> dict:
    """samples: (T_base_tool 4x4, corners (N,2) in the rectified left image). Returns the result dict
    with T_tool_cam / T_base_board as nested lists plus quality numbers."""
    obj = board_points(square_mm)
    R_w2c, t_w2c, R_b2g, t_b2g, T_cam_board = [], [], [], [], []
    for T_bt, corners in samples:
        ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float64), K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        Rc = cv2.Rodrigues(rvec)[0]
        T_cam_board.append(make_T(Rc, tvec.ravel()))
        R_w2c.append(Rc)
        t_w2c.append(tvec.reshape(3, 1))
        T_tb = np.linalg.inv(T_bt)  # base -> gripper
        R_b2g.append(T_tb[:3, :3])
        t_b2g.append(T_tb[:3, 3].reshape(3, 1))
    if len(R_w2c) < 4:
        raise ValueError(f"only {len(R_w2c)} usable views; need >= 4 (8+ is better)")
    R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(R_w2c, t_w2c, R_b2g, t_b2g)
    T_cam_tool = make_T(R_g2c, t_g2c.ravel())  # gripper -> cam maps tool points into the camera
    T_tool_cam = np.linalg.inv(T_cam_tool)
    T_board_base = make_T(R_b2w, t_b2w.ravel())
    T_base_board = np.linalg.inv(T_board_base)
    # consistency: each view's chain maps the board into BASE
    used = [s for s in samples][: len(T_cam_board)]
    pts = np.stack([(T_bt @ T_tool_cam @ T_cb @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]
                    for (T_bt, _), T_cb in zip(used, T_cam_board)])  # (V, N, 3)
    mean = pts.mean(0)
    spread = float(np.sqrt(((pts - mean) ** 2).sum(-1).mean()) * 1000)
    per_view = np.sqrt(((pts - mean) ** 2).sum(-1).mean(1)) * 1000
    # reprojection with the solved chain (board pose from the solution, not per-view PnP)
    reproj = []
    for (T_bt, corners) in used:
        T_cb = np.linalg.inv(T_bt @ T_tool_cam) @ T_base_board
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, None)
        reproj.append(np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1))
    reproj = np.concatenate(reproj)
    return {
        "views": len(T_cam_board),
        "T_tool_cam": T_tool_cam.tolist(), "T_base_board": T_base_board.tolist(),
        "camera_in_tool_mm": (T_tool_cam[:3, 3] * 1000).round(1).tolist(),
        "camera_axis_in_tool": T_tool_cam[:3, 2].round(3).tolist(),
        "spread_mm": round(spread, 2), "worst_view_mm": round(float(per_view.max()), 2),
        "reprojection_px": {"mean": round(float(reproj.mean()), 2), "max": round(float(reproj.max()), 2)},
        "board_height_mm": round(float(mean[:, 2].mean() * 1000), 1),
        "board_origin_cm": (T_base_board[:3, 3] * 100).round(1).tolist(),
    }


def save(result: dict, path: Path = HAND_EYE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, T_tool_cam=np.array(result["T_tool_cam"]), meta=json.dumps(result))


def load_T_tool_cam(path: Path = HAND_EYE_FILE) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run hand-eye-capture then hand-eye-solve")
    return np.load(path)["T_tool_cam"]


def capture(safe, cam, rect, *, center=(0.13, 0.0), z=0.07, yaw=0.0, settle_s: float = 0.8, out=print) -> int:
    """Visit capture_poses through SafeArm; save (encoder tool pose, rectified left image) per pose."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, T in capture_poses(center, z, yaw):
        r = safe.move_to(T, label=f"hand-eye {name}")
        if r.get("status") in ("cancelled", "held"):
            out(f"stopped at {name}: {r.get('status')}")
            break
        if not r.get("ok"):
            out(f"  skip {name}: {r.get('status')} {r.get('problems', '')}")
            continue
        time.sleep(settle_s)
        T_bt = safe.arm.state().tcp
        a, b, _ = cam.read()
        L, _ = rect.rectify(a, b)
        c = find_corners(L)
        if c is None:
            out(f"  {name}: board NOT visible in the left camera, skipped")
            continue
        cv2.imwrite(str(SAMPLES_DIR / f"{n:02d}_{name}.png"), L)
        np.savez(SAMPLES_DIR / f"{n:02d}_{name}.npz", T_base_tool=T_bt, corners=c)
        n += 1
        out(f"  {name}: saved ({n})")
    return n


def load_samples() -> list[tuple[np.ndarray, np.ndarray]]:
    return [(z["T_base_tool"], z["corners"]) for z in (np.load(f) for f in sorted(SAMPLES_DIR.glob("*.npz")))]
