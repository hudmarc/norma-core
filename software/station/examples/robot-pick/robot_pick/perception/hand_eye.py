"""Eye-in-hand calibration: where the (rectified left) camera sits on the tool.

A ChArUco board (a checkerboard with ID markers in the white squares) lies flat on the table, still.
Every corner it shows is identified by the markers, so a view needs only a patch of the board: the
A4 sheet is bigger than what the gripper cameras see from 7 cm. The arm visits poses around the
centre; at each we record the tool pose from the encoders (T_base_tool) and the identified corners
in the rectified left image. Views with too few corners are skipped. OpenCV's robot-world/hand-eye
solver then gives both T_tool_cam (camera in the tool frame) and T_base_board (board on the table).

Quality numbers:
  - spread: every view maps its corners into BASE through its own chain (encoders, mount, PnP); RMS
    distance from where the solved board puts those corners, in mm (how consistent the chain is)
  - board_height_mm: the board plane's height above the table (should be ~0 to +2 mm: paper/card)
  - reprojection: solved board -> each view's image through the chain, in px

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

HAND_EYE_FILE = ROOT / "calib" / "hand_eye.npz"
SAMPLES_DIR = ROOT / "calib" / "hand_eye_samples"
BOARD_FILE = ROOT / "calib" / "hand_eye_board.pdf"

SQUARES = (12, 17)  # columns x rows of squares: 11 x 16 = 176 inner corners
SQUARE_MM = 15.0  # as printed at 100 % ("actual size"); measure it and pass --square-mm
MARKER_RATIO = 11.0 / 15.0  # marker side / square side
DICTIONARY = cv2.aruco.DICT_5X5_250
MIN_CORNERS = 10  # per view; they must also span at least 3 columns and 3 rows


def board(square_mm: float = SQUARE_MM) -> cv2.aruco.CharucoBoard:
    s = square_mm / 1000.0
    return cv2.aruco.CharucoBoard(SQUARES, s, s * MARKER_RATIO, cv2.aruco.getPredefinedDictionary(DICTIONARY))


def board_points(square_mm: float, ids: np.ndarray | None = None) -> np.ndarray:
    """Inner-corner positions on the board (m, z = 0), all or only `ids`."""
    pts = np.asarray(board(square_mm).getChessboardCorners(), np.float64)
    return pts if ids is None else pts[np.asarray(ids).ravel()]


def write_board(path: Path = BOARD_FILE, dpi: int = 300) -> Path:
    """A4 portrait PDF with the board at true size, plus a 100 mm line to check the print scale."""
    from PIL import Image

    mm = dpi / 25.4
    W, H = int(round(210 * mm)), int(round(297 * mm))
    sq = int(round(SQUARE_MM * mm))
    bw, bh = SQUARES[0] * sq, SQUARES[1] * sq
    img = board().generateImage((bw, bh), marginSize=0, borderBits=1)
    page = np.full((H, W), 255, np.uint8)
    x0, y0 = (W - bw) // 2, int(round(12 * mm))
    page[y0:y0 + bh, x0:x0 + bw] = img
    y = y0 + bh + int(round(8 * mm))
    page[y:y + 4, x0:x0 + int(round(100 * mm))] = 0
    for x in (x0, x0 + int(round(100 * mm)) - 4):
        page[y - 20:y + 24, x:x + 4] = 0
    cv2.putText(page, f"100 mm line. Square = {SQUARE_MM:g} mm if printed at 100 % / actual size: measure it.",
                (x0, y + int(round(9 * mm))), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(path, resolution=dpi)
    return path


def detect(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(ids (N,), corners (N, 2) px) of the board corners visible in the image, or None when there
    are too few (or they lie on one line) for a pose."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board()).detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    ids = ids.ravel().astype(int)
    cols, rows = ids % (SQUARES[0] - 1), ids // (SQUARES[0] - 1)
    if len(set(cols)) < 3 or len(set(rows)) < 3:
        return None
    return ids, corners.reshape(-1, 2).astype(np.float64)


def draw(img_bgr: np.ndarray, found) -> np.ndarray:
    out = img_bgr.copy()
    if found is None:
        cv2.putText(out, "board: too few corners", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        return out
    ids, c = found
    cv2.aruco.drawDetectedCornersCharuco(out, c.reshape(-1, 1, 2).astype(np.float32), ids.reshape(-1, 1), (0, 255, 0))
    cv2.putText(out, f"board: {len(ids)} corners", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
    return out


def capture_poses(center=(0.13, 0.0), z: float = 0.07, yaw: float = 0.0) -> list[tuple[str, np.ndarray]]:
    """~12 tool poses around `center`, gripper down with the jaws at `yaw` (rad): shifts, yaw turns
    and the tilts the arm can reach there (sideways +-15 deg, backwards 15 deg; forwards runs
    joint 6 into its limit). Shifts and tilts are along BASE axes, so they do not depend on yaw."""
    cx, cy = center
    down = rot_rpy(-math.pi / 2, 0, yaw)
    out = []
    for name, dx, dy, dz, tilt_x, tilt_y, dyaw in [
        ("centre", 0, 0, 0, 0, 0, 0),
        ("yaw+25", 0, 0, 0, 0, 0, 25), ("yaw-25", 0, 0, 0, 0, 0, -25),
        ("left", 0, 0.03, 0, 0, 0, 0), ("right", 0, -0.03, 0, 0, 0, 0),
        ("near", -0.02, 0, 0.01, 0, 0, 0), ("far", 0.02, 0, 0, 0, 0, 0),
        ("lean-left", 0, 0.02, 0, -15, 0, 0), ("lean-right", 0, -0.02, 0, 15, 0, 0),
        ("lean-back", 0.01, 0, 0, 0, -15, 0),
        ("lean-back-left", 0, 0.02, 0, -12, -12, 10), ("lean-back-right", 0, -0.02, 0, 12, -12, -10),
    ]:
        R = rot_rpy(math.radians(tilt_x), math.radians(tilt_y), math.radians(dyaw)) @ down
        out.append((name, make_T(R, [cx + dx, cy + dy, z + dz])))
    return out


def solve(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]], K: np.ndarray, square_mm: float) -> dict:
    """samples: (T_base_tool 4x4, corner ids (N,), corners (N,2) in the rectified left image).
    Returns the result dict with T_tool_cam / T_base_board as nested lists plus quality numbers."""
    R_w2c, t_w2c, R_b2g, t_b2g, used = [], [], [], [], []
    for T_bt, ids, corners in samples:
        obj = board_points(square_mm, ids)
        ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(obj, corners.astype(np.float64), K, None, rvec, tvec)
        Rc = cv2.Rodrigues(rvec)[0]
        R_w2c.append(Rc)
        t_w2c.append(tvec.reshape(3, 1))
        T_tb = np.linalg.inv(T_bt)  # base -> gripper
        R_b2g.append(T_tb[:3, :3])
        t_b2g.append(T_tb[:3, 3].reshape(3, 1))
        used.append((T_bt, obj, corners, make_T(Rc, tvec.ravel())))
    if len(used) < 4:
        raise ValueError(f"only {len(used)} usable views; need >= 4 (8+ is better)")
    R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(R_w2c, t_w2c, R_b2g, t_b2g)
    T_tool_cam = np.linalg.inv(make_T(R_g2c, t_g2c.ravel()))  # gripper->cam maps tool points into the camera
    T_base_board = np.linalg.inv(make_T(R_b2w, t_b2w.ravel()))
    per_view, heights, reproj = [], [], []
    for T_bt, obj, corners, T_cb in used:
        h = np.c_[obj, np.ones(len(obj))].T
        seen = (T_bt @ T_tool_cam @ T_cb @ h).T[:, :3]  # this view's chain
        solved = (T_base_board @ h).T[:, :3]
        per_view.append(np.linalg.norm(seen - solved, axis=1))
        heights.append(seen[:, 2])
        T_cb_s = np.linalg.inv(T_bt @ T_tool_cam) @ T_base_board
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_cb_s[:3, :3])[0], T_cb_s[:3, 3], K, None)
        reproj.append(np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1))
    d = np.concatenate(per_view)
    reproj = np.concatenate(reproj)
    return {
        "views": len(used), "corners": int(len(d)),
        "T_tool_cam": T_tool_cam.tolist(), "T_base_board": T_base_board.tolist(),
        "camera_in_tool_mm": (T_tool_cam[:3, 3] * 1000).round(1).tolist(),
        "camera_axis_in_tool": T_tool_cam[:3, 2].round(3).tolist(),
        "spread_mm": round(float(np.sqrt((d ** 2).mean()) * 1000), 2),
        "worst_view_mm": round(float(max(np.sqrt((v ** 2).mean()) for v in per_view) * 1000), 2),
        "reprojection_px": {"mean": round(float(reproj.mean()), 2), "max": round(float(reproj.max()), 2)},
        "board_height_mm": round(float(np.concatenate(heights).mean() * 1000), 1),
        "board_origin_cm": (T_base_board[:3, 3] * 100).round(1).tolist(),
    }


def save(result: dict, path: Path = HAND_EYE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, T_tool_cam=np.array(result["T_tool_cam"]), meta=json.dumps(result))


def load_T_tool_cam(path: Path = HAND_EYE_FILE) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run hand-eye-capture then hand-eye-solve")
    return np.load(path)["T_tool_cam"]


def capture(safe, cam, rect, *, center=(0.13, 0.0), z=0.07, yaw=0.0, settle_s: float = 0.8,
            out=print, show=None) -> int:
    """Visit capture_poses through SafeArm; save (encoder tool pose, corner ids, corners, rectified
    left image) per pose. Poses where the board is not seen enough are skipped, not fatal."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    n = len(list(SAMPLES_DIR.glob("*.npz")))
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
        found = detect(L)
        if show is not None:
            show(draw(L, found))
        if found is None:
            out(f"  {name}: too few board corners in the left camera, skipped")
            continue
        ids, c = found
        cv2.imwrite(str(SAMPLES_DIR / f"{n:02d}_{name}.png"), L)
        np.savez(SAMPLES_DIR / f"{n:02d}_{name}.npz", T_base_tool=T_bt, ids=ids, corners=c)
        n += 1
        out(f"  {name}: saved, {len(ids)} corners ({n} samples)")
    return n


def load_samples() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return [(z["T_base_tool"], z["ids"], z["corners"])
            for z in (np.load(f) for f in sorted(SAMPLES_DIR.glob("*.npz"))) if "ids" in z]
