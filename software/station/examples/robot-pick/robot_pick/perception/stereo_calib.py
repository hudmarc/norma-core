"""Stereo calibration of the two gripper cameras with the ChArUco board, and rectification.

The same board as the hand-eye calibration (config.yaml hand_eye_board: 9 x 6 squares of 28 mm,
DICT_5X5_100), so one printed board does every camera calibration. Its markers identify each
corner, so a view needs only part of the board: close to the gripper, where the two cameras share
only a small field of view, a patch seen by both is enough. Corners are matched between the two
views by their ids.

    robot_pick calib-board              write calib/charuco_board.png (only if you need a new print)
    robot_pick calib-capture            live view http://localhost:8070, saves still pairs that both see
    robot_pick calib-solve              intrinsics + stereo pose + rectification -> calib/stereo.npz
                                        (--square-mm <measured> if the print is not exactly 28 mm)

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

from robot_pick import ROOT, calib_path
from robot_pick.perception.hand_eye import BoardSpec, Detection, board_points, detect

CALIB_DIR = ROOT / "calib"


def pairs_dir() -> Path:  # the active robot's (config robots.<name>.calib_dir)
    return calib_path("pairs")


def stereo_file() -> Path:
    return calib_path("stereo.npz")

MIN_PAIR_CORNERS = 12  # corners both cameras see, per pair (and not all on one line)


# -- board ---------------------------------------------------------------------------------------

def write_board(spec: BoardSpec, path: Path = CALIB_DIR / "charuco_board.png", dpi: int = 300,
                margin_mm: float = 10.0) -> Path:
    """The ChArUco board as an image to print at 100 % (new OpenCV layout) with a white margin: 9 x 6
    squares of 28 mm + 1 cm margins = 27.2 x 18.8 cm, A4 landscape."""
    px = spec.square_mm / 25.4 * dpi
    m = int(round(margin_mm / 25.4 * dpi))
    cols, rows = spec.squares
    img = spec.board(legacy=False).generateImage((int(round(cols * px)) + 2 * m, int(round(rows * px)) + 2 * m),
                                                 marginSize=m, borderBits=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


# -- detection -----------------------------------------------------------------------------------

def _read_as(img_bgr: np.ndarray, spec: BoardSpec, squares: tuple[int, int], legacy: bool) -> Detection | None:
    """The board read with one given orientation and layout (to match the other camera's reading)."""
    return detect(img_bgr, BoardSpec(tuple(squares), spec.square_mm, spec.marker_mm, spec.dictionary, legacy))


def _spans(ids: np.ndarray, squares: tuple[int, int]) -> bool:
    cols = squares[0] - 1
    return len(set(ids % cols)) >= 2 and len(set(ids // cols)) >= 2


def detect_pair(L: np.ndarray, R: np.ndarray, spec: BoardSpec, scale: float = 1.0):
    """(left detection, right detection, common corner ids) with both views read the same way, or
    None when they share fewer than MIN_PAIR_CORNERS corners. scale < 1 detects on smaller copies
    (fast, for the live view); corners are returned in full-resolution pixels."""
    if scale != 1.0:
        L = cv2.resize(L, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        R = cv2.resize(R, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dl = detect(L, spec)
    if dl is None:
        return None
    dr = _read_as(R, spec, dl.squares, dl.legacy)
    if dr is None:
        return None
    if scale != 1.0:
        dl = Detection(dl.ids, dl.corners / scale, dl.squares, dl.legacy)
        dr = Detection(dr.ids, dr.corners / scale, dr.squares, dr.legacy)
    common = np.intersect1d(dl.ids, dr.ids)
    if len(common) < MIN_PAIR_CORNERS or not _spans(common, dl.squares):
        return None
    return dl, dr, common


def _pick(d: Detection, ids: np.ndarray) -> np.ndarray:
    idx = {int(i): k for k, i in enumerate(d.ids)}
    return d.corners[[idx[int(i)] for i in ids]]


# -- capture -------------------------------------------------------------------------------------

def capture(cam, spec: BoardSpec, port: int = 8070, target: int = 25, still_px: float = 2.0,
            min_move: float = 0.06) -> int:
    """Live two-view page; auto-saves a pair when both views see enough of the same part of the
    board, it has been still for ~0.5 s and it differs from every saved pose (centre moved >
    min_move of the width, size changed, or turned)."""
    from robot_pick.app.web import LatestImageServer

    PAIRS_DIR = pairs_dir()
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    saved = sorted(PAIRS_DIR.glob("*_L.png"))
    poses: list[np.ndarray] = []  # (cx, cy, size, angle) of saved views, left image, normalised
    server = LatestImageServer(port, title="stereo calibration (ChArUco)")
    print(f"live view: http://localhost:{port}   saving to {PAIRS_DIR}   ({len(saved)} pairs already)  Ctrl+C stops")
    prev, still_since = None, None
    n = len(saved)
    try:
        while n < target:
            L, R, _ = cam.read()
            pair = detect_pair(L, R, spec, 0.5)
            msg, colour = f"show the same part of the board to both cameras (>= {MIN_PAIR_CORNERS} corners)", (0, 0, 255)
            if pair is not None:
                dl, _, common = pair
                cl = _pick(dl, common)
                moved = np.inf if prev is None or prev.shape != cl.shape else float(np.abs(cl - prev).max())
                prev = cl
                still_since = (still_since or time.time()) if moved < still_px * 2 else None
                w = L.shape[1]
                (cx, cy), (bw, bh), ang = cv2.minAreaRect(cl.astype(np.float32))
                pose = np.array([cx / w, cy / w, np.sqrt(bw * bh) / w, np.radians(ang)])
                new = all(np.linalg.norm(pose[:3] - p[:3]) > min_move or abs(pose[3] - p[3]) > 0.25 for p in poses)
                if not new:
                    msg, colour = "move/tilt the board to a new spot", (0, 165, 255)
                elif still_since is None or time.time() - still_since < 0.5:
                    msg, colour = f"hold still... ({len(common)} corners in both)", (0, 255, 255)
                else:
                    if detect_pair(L, R, spec) is not None:  # full resolution, as solve() will read it
                        cv2.imwrite(str(PAIRS_DIR / f"{n:02d}_L.png"), L)
                        cv2.imwrite(str(PAIRS_DIR / f"{n:02d}_R.png"), R)
                        poses.append(pose)
                        n += 1
                        print(f"saved pair {n}/{target} ({len(common)} common corners)")
                        msg, colour = f"saved {n}/{target}", (0, 255, 0)
                    still_since = None
            else:
                prev, still_since = None, None
            views = []
            for img, d in ((L, pair[0] if pair else None), (R, pair[1] if pair else None)):
                v = img.copy()
                if d is not None:
                    cv2.aruco.drawDetectedCornersCharuco(v, d.corners.reshape(-1, 1, 2).astype(np.float32),
                                                         d.ids.reshape(-1, 1), (0, 255, 0))
                views.append(cv2.resize(v, (960, 540)))
            view = np.hstack(views)
            cv2.putText(view, f"{msg}   [{n}/{target}]  left | right", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
            server.update(view)
    except KeyboardInterrupt:
        pass
    return n


# -- solve ---------------------------------------------------------------------------------------

def solve(spec: BoardSpec, square_mm: float | None = None, rational: bool = False, pairs_dir: Path | None = None,
          out: Path | None = None) -> dict:
    """Calibrate from the pairs in pairs_dir, save out (.npz), return the numbers. square_mm overrides
    the board's (measure the print)."""
    square_mm = square_mm or spec.square_mm
    pairs_dir, out = pairs_dir or globals()["pairs_dir"](), out or stereo_file()
    files = sorted(pairs_dir.glob("*_L.png"))
    objs, pl, pr, size = [], [], [], None
    for f in files:
        L, R = cv2.imread(str(f)), cv2.imread(str(f).replace("_L.png", "_R.png"))
        pair = detect_pair(L, R, spec)
        if pair is None:
            print(f"skip {f.name}: fewer than {MIN_PAIR_CORNERS} board corners seen by both cameras")
            continue
        dl, dr, common = pair
        size = L.shape[1], L.shape[0]
        objs.append(board_points(dl.squares, square_mm, common, dl.legacy, spec.dictionary).astype(np.float32))
        pl.append(_pick(dl, common).astype(np.float32).reshape(-1, 1, 2))
        pr.append(_pick(dr, common).astype(np.float32).reshape(-1, 1, 2))
    if len(objs) < 8:
        raise SystemExit(f"only {len(objs)} usable pairs in {pairs_dir} (of {len(files)}): capture at least 8 "
                         "(15-25 is better) with `calib-capture --fresh`; pairs of the old plain checkerboard "
                         "are not read any more")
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
        "board": f"ChArUco {spec.squares[0]}x{spec.squares[1]}, {square_mm:g} mm squares, {spec.dictionary}",
        "pairs_used": len(objs), "pairs_found": len(files), "corners_used": int(sum(len(o) for o in objs)),
        "image_size": list(size), "rational_model": rational,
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
    fingerprint: str = ""  # of the stereo.npz it came from (a depth correction belongs to one)

    @classmethod
    def load(cls, path: Path | None = None) -> "Rectifier":
        path = path or stereo_file()
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: this robot's cameras are not calibrated yet; run calib-capture "
                                    "and calib-solve (with --robot <name> for another robot)")
        z = np.load(path)
        size = tuple(int(v) for v in z["size"])
        m1 = cv2.initUndistortRectifyMap(z["K1"], z["D1"], z["R1"], z["P1"], size, cv2.CV_16SC2)
        m2 = cv2.initUndistortRectifyMap(z["K2"], z["D2"], z["R2"], z["P2"], size, cv2.CV_16SC2)
        baseline = float(-z["P2"][0, 3] / z["P2"][0, 0])
        from robot_pick.perception.depth_correction import stereo_fingerprint

        return cls((m1, m2), z["P1"], baseline, bool(z["swapped"]), size, z["R1"], stereo_fingerprint(path))

    @property
    def K(self) -> np.ndarray:
        return self.P1[:, :3]

    def rectify(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw frames in config order (left index, right index) -> rectified (left, right)."""
        left, right = (b, a) if self.swapped else (a, b)
        (m1a, m1b), (m2a, m2b) = self.maps
        return (cv2.remap(left, m1a, m1b, cv2.INTER_LINEAR), cv2.remap(right, m2a, m2b, cv2.INTER_LINEAR))
