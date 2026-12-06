"""Eye-in-hand calibration: where the (rectified left) camera sits on the tool.

A ChArUco board (a checkerboard with ID markers in the white squares) lies flat on the table, still.
Every corner it shows is identified by the markers, so a view needs only a patch of the board: the
board is bigger than what the gripper cameras see from 7 cm. The board is described in config.yaml
(hand_eye_board). The arm visits poses around the centre; at each we record the tool pose from the
encoders (T_base_tool) and the identified corners in the rectified left image. Views with too few
corners are skipped. OpenCV's robot-world/hand-eye solver then gives both T_tool_cam (camera in the
tool frame) and T_base_board (board on the table).

Board layout: boards made before OpenCV 4.6 (and "legacy" prints) place the markers differently
when the row count is even. Read with the other layout, a view is still self-consistent but every
corner is labelled one square over (measured: always the same shift, anywhere on the board). One
shift for every view only moves the board's origin, which T_tool_cam does not depend on; views read
with different layouts would disagree, though. So each detection keeps its layout, and solve()
expresses legacy-read corners in the new layout's frame (legacy_shift()) before anything else.
board_origin_cm may therefore be one square off the printed first corner; nothing uses it.

Quality numbers:
  - spread: every view maps its corners into BASE through its own chain (encoders, mount, PnP); RMS
    distance from where the solved board puts those corners, in mm (how consistent the chain is)
  - board_height_mm: the board plane's height above the table (should be ~0 to +2 mm: paper/card)
  - reprojection: solved board -> each view's image through the chain, in px

Camera pose in BASE at any time: T_base_cam = T_base_tool(from GET /arms) @ T_tool_cam.
"""
from __future__ import annotations

import functools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from robot_pick import calib_path
from robot_pick.kin.urdf_model import make_T, rot_rpy

def hand_eye_file() -> Path:  # the active robot's (config robots.<name>.calib_dir)
    return calib_path("hand_eye.npz")


def samples_dir() -> Path:
    return calib_path("hand_eye_samples")


MIN_CORNERS = 6  # per view; they must also span at least 2 columns and 2 rows (not on one line)


@dataclass(frozen=True)
class BoardSpec:
    squares: tuple[int, int]  # columns x rows of squares
    square_mm: float
    marker_mm: float
    dictionary: str = "DICT_5X5_100"
    legacy: bool | None = None  # None = auto

    @classmethod
    def from_config(cls, cfg: dict) -> "BoardSpec":
        b = cfg["hand_eye_board"]
        lg = b.get("legacy", "auto")
        return cls(tuple(b["squares"]), float(b["square_mm"]), float(b["marker_mm"]), b.get("dictionary", "DICT_5X5_100"),
                   None if lg in (None, "auto") else bool(lg))

    def board(self, squares: tuple[int, int] | None = None, legacy: bool = False) -> cv2.aruco.CharucoBoard:
        s = self.square_mm / 1000.0
        b = cv2.aruco.CharucoBoard(tuple(squares or self.squares), s, self.marker_mm / 1000.0,
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary)))
        b.setLegacyPattern(legacy)
        return b


@dataclass
class Detection:
    ids: np.ndarray  # (N,) corner ids
    corners: np.ndarray  # (N, 2) px
    squares: tuple[int, int]  # the orientation that matched
    legacy: bool  # the layout it was read with


def board_points(squares: tuple[int, int], square_mm: float, ids: np.ndarray | None = None,
                 legacy: bool = False, dictionary: str = "DICT_5X5_100") -> np.ndarray:
    """Inner-corner positions on the board (m, z = 0), all or only `ids` (row-major, as OpenCV numbers
    them), in the new layout's frame: corners read with the legacy layout are shifted into it."""
    cols = squares[0] - 1
    ids = np.arange(cols * (squares[1] - 1)) if ids is None else np.asarray(ids).ravel()
    s = square_mm / 1000.0
    pts = np.c_[(ids % cols + 1) * s, (ids // cols + 1) * s, np.zeros(len(ids))]
    if legacy:
        pts[:, :2] += np.array(legacy_shift(tuple(squares), dictionary)) * s
    return pts


@functools.lru_cache(maxsize=None)
def legacy_shift(squares: tuple[int, int], dictionary: str) -> tuple[int, int]:
    """(dx, dy) in squares to add to a legacy-read corner to put it in the new layout's frame.
    Measured once: render the board in the new layout, read it with the legacy one, compare labels."""
    spec = BoardSpec(squares, 20.0, 15.0, dictionary)
    q = 80  # px per square
    full = spec.board(squares, False).generateImage((squares[0] * q, squares[1] * q), marginSize=0, borderBits=1)
    # an interior patch, as a camera sees it (a whole board read with the wrong layout does not decode)
    m = q // 2
    img = np.full_like(full, 255)
    img[q:-q, m:-m] = full[q:-q, m:-m]
    shifts = []
    for legacy in (False, True):
        c, ids, _, _ = cv2.aruco.CharucoDetector(spec.board(squares, legacy)).detectBoard(img)
        if ids is None or len(ids) < 4:
            raise RuntimeError(f"cannot read a rendered {squares} board with legacy={legacy}")
        cols = squares[0] - 1
        lab = np.c_[ids.ravel() % cols + 1, ids.ravel() // cols + 1].astype(float)
        shifts.append(c.reshape(-1, 2) / q - lab)  # true square coordinate - label, in squares
    d = shifts[1]
    if np.abs(d - d.mean(0)).max() > 0.05 or np.abs(shifts[0]).max() > 0.05:
        raise RuntimeError(f"legacy reading of {squares} is not a pure shift: cannot mix layouts")
    return tuple(int(v) for v in np.round(d.mean(0)))


def detect(img_bgr: np.ndarray, spec: BoardSpec) -> Detection | None:
    """The board corners visible in the image, identified, or None when there are too few (or they
    lie on one line) for a pose. Tries both board orientations and (with legacy auto) both layouts;
    keeps the reading with the most corners (the right layout never finds fewer)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    best = None
    for squares in (spec.squares, spec.squares[::-1]):
        for legacy in ((False, True) if spec.legacy is None else (spec.legacy,)):
            corners, ids, _, _ = cv2.aruco.CharucoDetector(spec.board(squares, legacy)).detectBoard(gray)
            if ids is None or len(ids) < MIN_CORNERS:
                continue
            ids = ids.ravel().astype(int)
            cols = squares[0] - 1
            if len(set(ids % cols)) < 2 or len(set(ids // cols)) < 2:
                continue
            if best is None or len(ids) > len(best.ids):
                best = Detection(ids, corners.reshape(-1, 2).astype(np.float64), tuple(squares), legacy)
    return best


def draw(img_bgr: np.ndarray, found: Detection | None) -> np.ndarray:
    out = img_bgr.copy()
    if found is None:
        cv2.putText(out, "board: too few corners", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        return out
    cv2.aruco.drawDetectedCornersCharuco(out, found.corners.reshape(-1, 1, 2).astype(np.float32),
                                         found.ids.reshape(-1, 1), (0, 255, 0))
    cv2.putText(out, f"board: {len(found.ids)} corners  {found.squares[0]}x{found.squares[1]}"
                     f"{' legacy' if found.legacy else ''}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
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


def solve(samples: list[tuple], K: np.ndarray, square_mm: float, dictionary: str = "DICT_5X5_100") -> dict:
    """samples: (T_base_tool 4x4, corner ids (N,), corners (N,2) in the rectified left image, board
    squares as detected, legacy layout read). Returns the result dict with T_tool_cam / T_base_board
    as nested lists plus quality numbers."""
    if len({tuple(int(v) for v in sm[3]) for sm in samples}) > 1:
        raise ValueError("samples disagree about the board orientation: recapture with --fresh")
    R_w2c, t_w2c, R_b2g, t_b2g, used = [], [], [], [], []
    for T_bt, ids, corners, squares, legacy in samples:
        obj = board_points(tuple(int(v) for v in squares), square_mm, ids, bool(legacy), dictionary)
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


def save(result: dict, path: Path | None = None) -> None:
    path = path or hand_eye_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, T_tool_cam=np.array(result["T_tool_cam"]), meta=json.dumps(result))


def load_T_tool_cam(path: Path | None = None) -> np.ndarray:
    path = path or hand_eye_file()
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: this robot's camera-on-gripper calibration is not done yet; run "
                                "hand-eye-capture then hand-eye-solve (with --robot <name> for another robot)")
    return np.load(path)["T_tool_cam"]


def capture(safe, cam, rect, spec: BoardSpec, *, center=(0.13, 0.0), z=0.07, yaw=0.0, settle_s: float = 0.8,
            out=print, show=None) -> int:
    """Visit capture_poses through SafeArm; save (encoder tool pose, corner ids, corners, rectified
    left image) per pose. Poses where the board is not seen enough are skipped, not fatal."""
    SAMPLES_DIR = samples_dir()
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
        found = detect(L, spec)
        if show is not None:
            show(draw(L, found))
        if found is None:
            out(f"  {name}: too few board corners in the left camera, skipped")
            continue
        cv2.imwrite(str(SAMPLES_DIR / f"{n:02d}_{name}.png"), L)
        np.savez(SAMPLES_DIR / f"{n:02d}_{name}.npz", T_base_tool=T_bt, ids=found.ids, corners=found.corners,
                 squares=np.array(found.squares), legacy=found.legacy)
        n += 1
        out(f"  {name}: saved, {len(found.ids)} corners, layout {found.squares[0]}x{found.squares[1]}"
            f"{' legacy' if found.legacy else ''} ({n} samples)")
    return n


def load_samples() -> list[tuple]:
    return [(z["T_base_tool"], z["ids"], z["corners"], tuple(int(v) for v in z["squares"]), bool(z["legacy"]))
            for z in (np.load(f) for f in sorted(samples_dir().glob("*.npz"))) if "squares" in z]
