"""Second-opinion table clearance along a move, with robot-pick's own FK (kin/urdf_model.py).

The arm API checks contact with its placo model; SafeArm's own check used to look at link ORIGINS and
the tool point only. Origins say little: a jaw link's origin sits ~0.3 m from the jaw (the URDF puts
the prismatic joint origins there), and a gripper tilted or turned over puts the jaw tips or the
cameras well below the tool point. This checks, at every sample of the move:
  - every link mesh's lowest vertex (meshes from the URDF's assets folder; exact for a mesh),
    including both jaws at the opening the move ends with (the URDF mimic joints move them),
  - the stereo camera pair as a box (calib/hand_eye.npz: left camera in the tool frame; the right one
    +69.7 mm along its x; the housing size is an estimate),
  - links whose height no joint changes (base, base servo, yaw link, shoulder servo) are skipped.
Samples: the straight joint line AND the equal-rate servo path (every servo gets the same speed, so a
single-goal move is NOT the straight line: small joint moves finish first), <= 1 deg per joint.

No workspace bounds here: arm/work_area.py is the single source of those.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robot_pick.kin.urdf_model import RobotModel

STEP_RAD = math.radians(1.0)
# Bodies whose height above the table no joint changes (0 / 1.1 / 0.8 / 5.6 cm by design).
FIXED_HEIGHT = frozenset({"base_link", "ST3215_1_v1_1", "Joint_01_1", "ST3215_2_v1_1", "table_surface"})
STEREO_BASELINE_M = 0.0697
CAMERA_HALF_WIDTH_M, CAMERA_BACK_M, CAMERA_FRONT_M = 0.020, 0.025, 0.010  # housing estimate: measure it


@functools.lru_cache(maxsize=64)
def read_stl_vertices(path: Path) -> np.ndarray:
    """Unique vertices (n, 3) of a binary or ASCII STL, in file units (cached: every SafeArm loads them)."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            return np.unique(rec["v"].reshape(-1, 3).astype(float), axis=0)
    pts = [ln.split()[1:4] for ln in data.decode(errors="replace").splitlines() if ln.strip().startswith("vertex")]
    return np.unique(np.array(pts, dtype=float), axis=0)


def camera_box_corners(T_tool_cam: np.ndarray, baseline_m: float = STEREO_BASELINE_M) -> np.ndarray:
    """(8, 3) corners, in the tool frame, of one box around both cameras and the mount between them."""
    xs = (-CAMERA_HALF_WIDTH_M, baseline_m + CAMERA_HALF_WIDTH_M)
    c = np.array([[x, y, z] for x in xs for y in (-CAMERA_HALF_WIDTH_M, CAMERA_HALF_WIDTH_M)
                  for z in (-CAMERA_BACK_M, CAMERA_FRONT_M)])
    return c @ T_tool_cam[:3, :3].T + T_tool_cam[:3, 3]


def straight_path(q0, q1, step: float = STEP_RAD) -> np.ndarray:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(1, math.ceil(float(np.max(np.abs(q1[:7] - q0[:7]))) / step - 1e-9))
    return q0 + (q1 - q0) * np.linspace(0, 1, n + 1)[:, None]


def servo_path(q0, q1, step: float = STEP_RAD) -> np.ndarray:
    """Equal-rate model of a single-goal move: each joint advances at the common rate, stops at its goal."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = q1 - q0
    span = float(np.max(np.abs(d[:7])))
    if span == 0:
        return np.vstack([q0, q1])
    s = np.unique(np.concatenate([np.linspace(0, span, max(1, math.ceil(span / step - 1e-9)) + 1), np.abs(d[:7])]))
    arm = q0[:7] + np.sign(d[:7]) * np.minimum(np.abs(d[:7])[None], s[:, None])
    return np.hstack([arm, q0[7:] + d[7:] * (s / span)[:, None]])


@dataclass
class MoveClearance:
    min_clearance_m: float  # lowest point of any checked body above the table, over the whole move
    lowest: str  # which body
    at: float  # where on the move (0 = start, 1 = goal, along the path that had the lowest point)
    start_clearance_m: float
    samples: int
    problems: list[str] = field(default_factory=list)


class ToolClearance:
    def __init__(self, model: RobotModel, mesh_dir: Path | None, T_tool_cam: np.ndarray | None = None):
        self.model = model
        self.verts: dict[str, np.ndarray] = {}
        if mesh_dir is not None:
            for v in model.visuals:
                if v.link in FIXED_HEIGHT:
                    continue
                pts = read_stl_vertices(Path(mesh_dir) / v.mesh) * np.asarray(v.scale)
                pts = pts @ v.T_origin[:3, :3].T + v.T_origin[:3, 3]
                self.verts[v.link] = np.vstack([self.verts[v.link], pts]) if v.link in self.verts else pts
        self.camera = None if T_tool_cam is None else camera_box_corners(np.asarray(T_tool_cam, float))

    @classmethod
    def from_config(cls, model: RobotModel, cfg: dict) -> ToolClearance | None:
        """Meshes from config `urdf`'s assets folder, cameras from config `cameras.hand_eye`. None when
        the meshes are not there (then SafeArm keeps its origin-based check only)."""
        from robot_pick import ROOT

        mesh_dir = (ROOT / cfg.get("urdf", "")).parent / "assets"
        if not cfg.get("urdf") or not mesh_dir.is_dir():
            return None
        he = ROOT / cfg.get("cameras", {}).get("hand_eye", "calib/hand_eye.npz")
        T = np.load(he)["T_tool_cam"] if he.is_file() else None
        return cls(model, mesh_dir, T)

    def heights(self, q8) -> dict[str, float]:
        """Lowest point (m above the table) of every checked body at one configuration."""
        poses = self.model.fk_all(q8)
        out = {}
        for link, V in self.verts.items():
            T = poses.get(link)
            if T is not None:
                out[link] = float(np.min(V @ T[2, :3]) + T[2, 3])
        if self.camera is not None and "tcp" in poses:
            T = poses["tcp"]
            out["cameras"] = float(np.min(self.camera @ T[2, :3]) + T[2, 3])
        return out

    def move(self, q0, q1, min_clearance_m: float) -> MoveClearance:
        """Check the move q0 -> q1 (8 motor angles each). A body already below min_clearance_m at the
        start may stay low but never get lower (the existing SafeArm rule for a start on the table)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        start = self.heights(q0)
        best = (math.inf, "", 0.0)
        n = 0
        worst_by_body: dict[str, float] = {}
        for path in (straight_path(q0, q1), servo_path(q0, q1)):
            for k, q in enumerate(path):
                n += 1
                for body, h in self.heights(q).items():
                    worst_by_body[body] = min(worst_by_body.get(body, math.inf), h)
                    if h < best[0]:
                        best = (h, body, k / max(1, len(path) - 1))
        problems = []
        for body, h in sorted(worst_by_body.items(), key=lambda kv: kv[1]):
            s = start.get(body, math.inf)
            if h < min_clearance_m and not (s < min_clearance_m and h >= s - 1e-4):
                problems.append(f"{body} passes {h * 100:.1f} cm above the table (min {min_clearance_m * 100:.0f} cm; "
                                "meshes, jaw tips and cameras along the servo path)")
        start_min = min(start.values()) if start else math.nan
        return MoveClearance(best[0], best[1], best[2], start_min, n, problems)
