"""Swept-path checks for the motion executor: table clearance with a margin, self-collision, dense
interpolation, and IK that cannot flip to another arm branch. Pure functions: no I/O, no hardware.

Frames and units: metres and radians; z = 0 is the table top in both the URDF and the API world frame.
Joint vectors are the 8 motor angles (joints 1-7, then the gripper gear, rev_motor_08: 0 rad = jaws
OPEN, upper limit 2.2028 rad = CLOSED; `gripper_angle(model, fraction)` converts the API's 0 = closed
.. 1 = open fraction).

What is checked (`path_clearance`), at every sample of a path densified to <= 1 deg per joint:
  - the signed height above the table of every collision mesh that moves (exact: the lowest vertex),
    both jaws at their actual opening (the extreme openings on the path when the gripper moves),
    the stereo camera pair (box, from the 2026-12-05 hand-eye calibration) and an optional held
    object (box in the tool frame). base_link, ST3215_1, Joint_01_1 and ST3215_2 sit 0-5.6 cm above
    the table at a height no joint changes, so they are not part of the margin.
  - every body >= margin_m + sag_margin_m, except inside a validated straight vertical segment at the
    end (`low_ok_from`, the grasp approach) or the start (`low_ok_until`, the lift out): there the
    tool group (gripper, jaws, cameras, held object) only has to stay >= sag_margin_m and the tool
    point must not go under the segment's low end (the planned grasp height); arm links keep the
    full margin. The segment is verified, not trusted: tool axis within `axis_tol_rad` of straight
    down, tool point within `vertical_tol_m` of the low end in xy, z monotone.
  - self-collision with model.collisions() pairs (contact), excluding pairs already touching at the
    first sample (as service._check_path does). That makes a path and its reverse differ: a descent
    from a pose with the wrist at its contact angle (Joint_05/06 from q6 = 99.7 deg) passes, the lift
    back up to it does not. Validate the lift-out (low_ok_until) BEFORE starting a descent.
  - a body that starts below its required clearance is NOT exempted (unlike SafeArm's "already low,
    not getting lower"): a sideways move at grasp height would pass that rule. Leave a low pose by the
    verified vertical lift (low_ok_until); anything else is refused and needs an operator.

Inter-sample error: at <= 1 deg steps the lowest point between two samples is at most ~r*dq^2/8 below
the lower sample (second order, < 0.1 mm for this 0.5 m arm); tests compare against 0.25 deg sampling.

What the servos really do: the service writes ONE goal and the same speed to every servo, so each joint
turns at the same rate and the small moves finish first. That is not the straight joint-space line.
`servo_path` models it; `move_clearance` checks both. A segment that must be straight in Cartesian
space (the vertical approach) is only straight on the hardware if the executor streams the dense
waypoints of `straight_line` (small goal steps), not when it sends the final goal alone.

The model is stateful (placo): these functions set its joints. Hold the service's model lock.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from elrobot_ik.kinematics.ik import IKResult, IKSolver
from elrobot_ik.kinematics.model import TCP_FRAME, ElrobotModel
from elrobot_ik.kinematics.transforms import rotation_angle

DEFAULT_MARGIN_M = 0.04
# Real jaw tips sat 8.8-10.8 mm below the FK tool point at 11-17 cm reach (2026-12-05, older calibration)
# plus ~4 mm repeatability: pass this as sag_margin_m on the real arm. The default stays 0 (pure model).
RECOMMENDED_SAG_MARGIN_M = 0.012
DENSE_STEP_RAD = math.radians(1.0)

# Bodies whose height above the table no joint changes: base on the table (0 cm), base servo (1.1 cm),
# yaw link (0.8 cm), shoulder servo (5.6 cm). Their height is a design fact, not a path property.
FIXED_HEIGHT_LINKS = frozenset({"base_link", "ST3215_1_v1_1", "Joint_01_1", "ST3215_2_v1_1"})
JAW_LINKS = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1")
GRIPPER_DRIVEN_LINKS = (*JAW_LINKS, "Gripper_Gear_v1_1")  # move with the gripper angle
TOOL_LINKS = frozenset({"Gripper_Base_v1_1", "ST3215_8_v1_1", *GRIPPER_DRIVEN_LINKS})
TOOL_BOX_PREFIXES = ("camera:", "held:")


@dataclass(frozen=True)
class ToolBox:
    """A box rigidly attached to the tool: centre and half extents in the tcp frame (tcp +Y = approach
    axis, X = jaw closing direction), axes given by the columns of R (default: the tcp axes)."""

    name: str
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    R: tuple[tuple[float, float, float], ...] | None = None

    def corners(self) -> np.ndarray:
        """(8, 3) corners in the tcp frame."""
        s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        local = s * np.asarray(self.half_extents, dtype=float)
        R = np.eye(3) if self.R is None else np.asarray(self.R, dtype=float)
        return local @ R.T + np.asarray(self.center, dtype=float)


# Rectified LEFT camera in the tcp frame, from robot-pick calib/hand_eye.npz (2026-12-05, 12 views,
# 3.7 mm RMS spread). The right camera sits +69.7 mm along the left camera's x (stereo baseline).
T_TOOL_LEFT_CAMERA = np.array([
    [0.99961288, -0.02642876, -0.00869537, -0.03537435],
    [-0.00418979, -0.45195819, 0.89202928, -0.05711507],
    [-0.02750517, -0.89164753, -0.45189396, 0.06398253],
    [0.0, 0.0, 0.0, 1.0],
])
STEREO_BASELINE_M = 0.0697
# Camera housing: NOT in the repo (no camera geometry in the URDF). Conservative estimate around each
# optical centre: +-20 mm across the board, 25 mm behind the lens (board, mount, connector), 10 mm in
# front of it (lens). Measure on the hardware.
CAMERA_HALF_WIDTH_M = 0.020
CAMERA_BACK_M = 0.025
CAMERA_FRONT_M = 0.010


def camera_pair_box(T_tool_left: np.ndarray = T_TOOL_LEFT_CAMERA, baseline_m: float = STEREO_BASELINE_M,
                    half_width_m: float = CAMERA_HALF_WIDTH_M, back_m: float = CAMERA_BACK_M,
                    front_m: float = CAMERA_FRONT_M) -> ToolBox:
    """One box around both cameras and the mount between them (camera frame: x right, z optical axis)."""
    c_cam = np.array([baseline_m / 2, 0.0, (front_m - back_m) / 2])
    half = (baseline_m / 2 + half_width_m, half_width_m, (front_m + back_m) / 2)
    R = np.asarray(T_tool_left, dtype=float)[:3, :3]
    center = R @ c_cam + np.asarray(T_tool_left, dtype=float)[:3, 3]
    return ToolBox("camera:stereo_pair", tuple(map(float, center)), tuple(map(float, half)),
                   tuple(tuple(map(float, row)) for row in R))


DEFAULT_CAMERA_BOXES: tuple[ToolBox, ...] = (camera_pair_box(),)


def held_box(width_m: float, depth_m: float, height_m: float, grip_depth_m: float = 0.0) -> ToolBox:
    """A held object as a box: `width_m` across the jaws (tool X), `height_m` along the approach axis,
    `depth_m` along tool Z, gripped `grip_depth_m` below its top (its top sits that far above the tool
    point, toward the wrist)."""
    cy = height_m / 2 - grip_depth_m  # +Y points away from the wrist (down when vertical)
    return ToolBox("held:object", (0.0, cy, 0.0), (width_m / 2, height_m / 2, depth_m / 2))


def gripper_angle(model: ElrobotModel, fraction: float) -> float:
    """API opening fraction (0 = closed, 1 = open) -> rev_motor_08 angle (rad), as the service maps it."""
    lim = model.joint_limits[7]
    return lim.upper - float(fraction) * (lim.upper - lim.lower)


@dataclass
class ClearanceReport:
    ok: bool
    min_clearance_m: float  # lowest signed height above the table of any checked body on the whole path
    worst_link: str  # the body at that point
    worst_index: int  # index into the given q_path of the sample at (or just before) that point
    problems: list[str] = field(default_factory=list)
    self_pairs: list[tuple[str, str]] = field(default_factory=list)  # new self-contacts along the path
    clearances_m: np.ndarray = field(default_factory=lambda: np.zeros(0))  # per dense sample: min over bodies
    required_m: np.ndarray = field(default_factory=lambda: np.zeros(0))  # per dense sample: what the tool group needed
    dense_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 8)))  # the (M, 8) configurations checked
    source_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # q_path index per dense sample


# -- interpolation ------------------------------------------------------------------------------


def densify(q0: Sequence[float], q1: Sequence[float], max_step_rad: float = DENSE_STEP_RAD) -> np.ndarray:
    """(n, len(q)) samples of the straight joint-space line from q0 to q1, both ends included, no arm
    joint (the first 7) moving more than max_step_rad between samples."""
    a, b = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    span = float(np.max(np.abs(b[:7] - a[:7]))) if len(a) else 0.0
    n = max(1, math.ceil(span / max_step_rad - 1e-9))
    return a + (b - a) * np.linspace(0.0, 1.0, n + 1)[:, None]


def densify_path(q_path, max_step_rad: float = DENSE_STEP_RAD) -> tuple[np.ndarray, np.ndarray]:
    """Densify every segment of a waypoint path. Returns (dense (M, n), source index (M,)): the index of
    the waypoint each dense sample starts from."""
    Q = np.atleast_2d(np.asarray(q_path, dtype=float))
    if len(Q) == 1:
        return Q.copy(), np.zeros(1, dtype=int)
    out, src = [Q[:1]], [0]
    for i in range(len(Q) - 1):
        seg = densify(Q[i], Q[i + 1], max_step_rad)[1:]
        out.append(seg)
        src += [i] * (len(seg) - 1) + [i + 1]
    return np.vstack(out), np.asarray(src, dtype=int)


def servo_path(q0: Sequence[float], q1: Sequence[float], max_step_rad: float = DENSE_STEP_RAD) -> np.ndarray:
    """The joint path a single-goal move really takes: every servo gets the same speed, so each joint
    advances at the same rate and stops at its goal (small moves finish first). Samples every
    max_step_rad of the common travel, plus each joint's arrival (the corners)."""
    a, b = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    d = b - a
    span = float(np.max(np.abs(d[:7])))
    if span == 0.0:
        return np.vstack([a, b])
    n = max(1, math.ceil(span / max_step_rad - 1e-9))
    s = np.unique(np.concatenate([np.linspace(0.0, span, n + 1), np.abs(d[:7])]))
    s = s[(s >= 0.0) & (s <= span)]
    arm = a[:7] + np.sign(d[:7]) * np.minimum(np.abs(d[:7])[None, :], s[:, None])
    grip = a[7:] + d[7:] * (s / span)[:, None]  # the gripper's own timing is unknown: take it linear
    return np.hstack([arm, grip])


# -- clearance ----------------------------------------------------------------------------------


def _body_heights(model: ElrobotModel, verts: dict[str, np.ndarray], links: Sequence[str]) -> dict[str, float]:
    out = {}
    for name in links:
        T = model.frame_urdf(name)
        out[name] = float(np.min(verts[name] @ T[2, :3]) + T[2, 3])
    return out


def _tool_heights(model: ElrobotModel, boxes: Sequence[ToolBox], corners: list[np.ndarray]) -> tuple[dict[str, float], np.ndarray]:
    T = model.frame_urdf(TCP_FRAME)
    return {b.name: float(np.min(c @ T[2, :3]) + T[2, 3]) for b, c in zip(boxes, corners)}, T


def _is_tool_body(name: str) -> bool:
    return name in TOOL_LINKS or name.startswith(TOOL_BOX_PREFIXES)


def _validate_vertical(tcp: np.ndarray, axes: np.ndarray, low_end: int, approach: bool, vertical_tol_m: float,
                       axis_tol_rad: float, z_tol_m: float) -> list[str]:
    """tcp (k, 3) positions and axes (k, 3) approach directions in the URDF frame (z up) of the segment."""
    problems = []
    tilt = np.degrees(np.arccos(np.clip(-axes[:, 2], -1.0, 1.0)))
    if np.max(tilt) > math.degrees(axis_tol_rad):
        problems.append(f"low segment: the gripper tilts {np.max(tilt):.1f} deg from vertical (max {math.degrees(axis_tol_rad):.1f})")
    drift = np.linalg.norm(tcp[:, :2] - tcp[low_end, :2], axis=1)
    if np.max(drift) > vertical_tol_m:
        problems.append(f"low segment: the tool point drifts {np.max(drift) * 1e3:.1f} mm sideways from the vertical line "
                        f"(max {vertical_tol_m * 1e3:.1f} mm)")
    dz = np.diff(tcp[:, 2])
    if (approach and np.max(dz, initial=0.0) > z_tol_m) or (not approach and np.min(dz, initial=0.0) < -z_tol_m):
        problems.append("low segment: the tool point does not move monotonically " + ("down" if approach else "up"))
    if np.min(tcp[:, 2]) < tcp[low_end, 2] - z_tol_m:
        problems.append(f"low segment: the tool point dips {(tcp[low_end, 2] - np.min(tcp[:, 2])) * 1e3:.1f} mm under "
                        "the planned grasp height")
    return problems


def path_clearance(
    model: ElrobotModel,
    q_path,
    *,
    gripper: float | None = None,
    margin_m: float = DEFAULT_MARGIN_M,
    sag_margin_m: float = 0.0,
    low_ok_from: int | None = None,
    low_ok_until: int | None = None,
    held_object: ToolBox | None = None,
    cameras: Sequence[ToolBox] = DEFAULT_CAMERA_BOXES,
    check_self: bool = True,
    max_step_rad: float = DENSE_STEP_RAD,
    vertical_tol_m: float = 0.003,
    axis_tol_rad: float = math.radians(5.0),
) -> ClearanceReport:
    """Check a joint path (N, 8) against the table (signed distance, with margin) and itself.

    gripper: rev_motor_08 angle (rad; 0 = open) held for the whole path; None = the path's own column 7
      (when it changes, both extreme openings are checked at every sample).
    low_ok_from: q_path index from which the path is the final vertical grasp approach (to its end).
    low_ok_until: q_path index up to which the path is the vertical lift out of a grasp (from its start).
    """
    Q = np.atleast_2d(np.asarray(q_path, dtype=float))
    if Q.shape[1] == 7:
        Q = np.hstack([Q, np.full((len(Q), 1), 0.0 if gripper is None else gripper)])
    if Q.shape[1] != 8:
        raise ValueError("q_path must be (N, 8) motor angles")
    if gripper is not None:
        Q = Q.copy()
        Q[:, 7] = gripper
    dense, src = densify_path(Q, max_step_rad)
    openings = sorted({float(Q[:, 7].min()), float(Q[:, 7].max())})
    verts = model.collision_vertices()
    moving = [n for n in verts if n not in FIXED_HEIGHT_LINKS]
    driven = [n for n in GRIPPER_DRIVEN_LINKS if n in verts]
    rigid = [n for n in moving if n not in GRIPPER_DRIVEN_LINKS]
    boxes = [*cameras, *([held_object] if held_object is not None else [])]
    corners = [b.corners() for b in boxes]
    required_all = margin_m + sag_margin_m

    m = len(dense)
    low = np.zeros(m, dtype=bool)
    segments: list[tuple[np.ndarray, int, bool]] = []  # (dense indices, low end within them, approach?)
    if low_ok_from is not None:
        idx = np.flatnonzero(src >= int(low_ok_from)) if low_ok_from > 0 else np.arange(m)
        segments.append((idx, len(idx) - 1, True))
    if low_ok_until is not None:
        idx = np.flatnonzero(src < int(low_ok_until)) if low_ok_until < len(Q) - 1 else np.arange(m)
        idx = np.append(idx, idx[-1] + 1) if len(idx) and idx[-1] + 1 < m else idx  # the segment ends ON that waypoint
        segments.append((idx, 0, False))

    clear = np.full(m, np.inf)
    req_tool = np.full(m, required_all)
    worst = (math.inf, "", 0)
    problems: list[str] = []
    viol: dict[str, tuple[float, int, float]] = {}  # body -> (clearance, dense index, required)
    tcp = np.zeros((m, 3))
    axes = np.zeros((m, 3))
    per_sample: list[dict[str, float]] = []
    for k, q in enumerate(dense):
        heights: dict[str, float] = {}
        for g in openings:
            model.set_angles([*q[:7], g])
            for name, h in _body_heights(model, verts, driven).items():
                heights[name] = min(heights.get(name, math.inf), h)
        heights.update(_body_heights(model, verts, rigid))
        tool_h, T_tcp = _tool_heights(model, boxes, corners)
        heights.update(tool_h)
        tcp[k] = T_tcp[:3, 3]
        axes[k] = T_tcp[:3, 1]
        per_sample.append(heights)
        name = min(heights, key=heights.get)
        clear[k] = heights[name]
        if clear[k] < worst[0]:
            worst = (clear[k], name, k)

    for idx, low_end, approach in segments:
        if len(idx) == 0:
            continue
        bad = _validate_vertical(tcp[idx], axes[idx], low_end, approach, vertical_tol_m, axis_tol_rad, 0.001)
        if bad:
            problems += bad  # not waived: the segment keeps the full margin
        else:
            low[idx] = True

    for k, heights in enumerate(per_sample):
        if low[k]:
            req_tool[k] = sag_margin_m
        for name, h in heights.items():
            need = req_tool[k] if _is_tool_body(name) else required_all
            if h < need - 1e-9 and (name not in viol or h - need < viol[name][0] - viol[name][2]):
                viol[name] = (h, k, need)
    for name, (h, k, need) in sorted(viol.items(), key=lambda kv: kv[1][0] - kv[1][2]):
        problems.append(f"{name} {h * 100:.1f} cm above the table at sample {int(src[k])} (needs {need * 100:.1f} cm)")

    self_pairs: list[tuple[str, str]] = []
    if check_self:
        start = model.collisions([*dense[0][:7], dense[0][7]])
        known = {frozenset(p) for p in start.self_pairs}
        seen: set[frozenset[str]] = set()
        for k, q in enumerate(dense[1:], start=1):
            rep = model.collisions(list(q))
            for p in rep.self_pairs:
                key = frozenset(p)
                if key not in known and key not in seen:
                    seen.add(key)
                    self_pairs.append(tuple(p))
                    problems.append(f"self-collision {p[0]} / {p[1]} at sample {int(src[k])}")

    return ClearanceReport(
        ok=not problems,
        min_clearance_m=float(worst[0]),
        worst_link=worst[1],
        worst_index=int(src[worst[2]]),
        problems=problems,
        self_pairs=self_pairs,
        clearances_m=clear,
        required_m=req_tool,
        dense_path=dense,
        source_index=src,
    )


def move_clearance(model: ElrobotModel, q0: Sequence[float], q1: Sequence[float], **kw) -> ClearanceReport:
    """A single-goal move as the service drives it: the straight joint line AND the equal-rate servo path
    (see servo_path); the worse report, with both sets of problems. Low segments are not supported here
    (a single-goal move is not a straight vertical line): use straight_line + path_clearance."""
    if kw.get("low_ok_from") is not None or kw.get("low_ok_until") is not None:
        raise ValueError("move_clearance has no low segment; stream a straight_line path instead")
    step = kw.get("max_step_rad", DENSE_STEP_RAD)
    a = path_clearance(model, densify(q0, q1, step), **kw)
    b = path_clearance(model, servo_path(q0, q1, step), **kw)
    worse = a if a.min_clearance_m <= b.min_clearance_m else b  # worst_index: a sample of worse.dense_path
    worse.problems = list(dict.fromkeys([*a.problems, *[f"(servo path) {p}" for p in b.problems]]))
    worse.self_pairs = list(dict.fromkeys([*a.self_pairs, *b.self_pairs]))
    worse.ok = a.ok and b.ok
    return worse


# -- continuous IK ------------------------------------------------------------------------------


def solve_continuous(
    solver: IKSolver,
    T_world_tcp: np.ndarray,
    seed: Sequence[float],
    max_delta_rad: float,
    *,
    accept: Callable[[list[float]], bool] | None = None,
    pos_tol_m: float = 0.001,
    ang_tol_rad: float = math.radians(0.5),
) -> IKResult | None:
    """IK for a pose that must stay on the seed's arm branch: the nearest solution whose largest arm-joint
    change from the seed is <= max_delta_rad (and that passes `accept`), within pos_tol_m / ang_tol_rad
    of the target. None when there is none: no branch flip is ever returned."""
    seed = [float(a) for a in seed]
    s7 = np.asarray(seed[:7])

    def ok(q: list[float]) -> bool:
        return float(np.max(np.abs(np.asarray(q[:7]) - s7))) <= max_delta_rad and (accept is None or accept(q))

    res = solver.solve_pose(T_world_tcp, seed, accept=ok, nearest=True)
    if not res.accepted or res.position_error > pos_tol_m or res.angle_error > ang_tol_rad:
        return None
    return res


def _interp_pose(T0: np.ndarray, T1: np.ndarray, t: float) -> np.ndarray:
    """Linear position, constant-rate rotation (axis-angle of R0^T R1) between two poses."""
    R0, R1 = T0[:3, :3], T1[:3, :3]
    dR = R0.T @ R1
    ang = rotation_angle(dR)
    if ang < 1e-9:
        R = R0
    else:
        w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        if np.linalg.norm(w) < 1e-9:  # 180 deg: any perpendicular axis works for the interpolation
            axis = np.linalg.eigh(dR + np.eye(3))[1][:, -1]
        else:
            axis = w / np.linalg.norm(w)
        a = ang * t
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = R0 @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (1 - t) * T0[:3, 3] + t * T1[:3, 3]
    return T


def straight_line(
    solver: IKSolver,
    T0: np.ndarray,
    T1: np.ndarray,
    seed: Sequence[float],
    step_m: float = 0.005,
    max_joint_step_rad: float = math.radians(10.0),
    *,
    dense_step_rad: float = DENSE_STEP_RAD,
    max_dev_m: float = 0.001,
    accept: Callable[[list[float]], bool] | None = None,
) -> np.ndarray | None:
    """A dense joint path (M, 8) whose tool point follows the straight segment T0 -> T1 (world tcp poses),
    starting from `seed` (8 angles at or near T0). Waypoints every step_m are solved with
    solve_continuous (no joint more than max_joint_step_rad per waypoint), then densified to
    dense_step_rad; every dense sample's tool point must lie within max_dev_m of the segment.
    None when IK fails, would flip branch, or the joint interpolation leaves the line."""
    model = solver.model
    T0, T1 = np.asarray(T0, dtype=float), np.asarray(T1, dtype=float)
    seed = [float(a) for a in seed]
    length = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    turn = rotation_angle(T0[:3, :3].T @ T1[:3, :3])
    n = max(1, math.ceil(length / step_m - 1e-9), math.ceil(turn / math.radians(5.0) - 1e-9))

    at_seed = model.fk(seed)
    if np.linalg.norm(at_seed[:3, 3] - T0[:3, 3]) <= max_dev_m and rotation_angle(at_seed[:3, :3].T @ T0[:3, :3]) <= math.radians(0.5):
        q_prev = list(seed)
    else:
        first = solve_continuous(solver, T0, seed, max_joint_step_rad, accept=accept)
        if first is None:
            return None
        q_prev = list(first.angles)
    waypoints = [q_prev]
    for k in range(1, n + 1):
        res = solve_continuous(solver, _interp_pose(T0, T1, k / n), q_prev, max_joint_step_rad, accept=accept)
        if res is None:
            return None
        q_prev = list(res.angles)
        waypoints.append(q_prev)
    dense, _ = densify_path(np.asarray(waypoints), dense_step_rad)

    p0, p1 = T0[:3, 3], T1[:3, 3]
    u = (p1 - p0) / length if length > 0 else np.zeros(3)
    for q in dense:
        p = model.fk(q)[:3, 3]
        t = float(np.clip((p - p0) @ u, 0.0, length))
        if np.linalg.norm(p - (p0 + t * u)) > max_dev_m:
            return None
    return dense


def tcp_world_path(model: ElrobotModel, q_path) -> np.ndarray:
    """(N, 3) tool points of a joint path, world frame (for drawing and tests)."""
    return np.array([model.fk(q)[:3, 3] for q in np.atleast_2d(np.asarray(q_path, dtype=float))])


__all__ = [
    "DEFAULT_CAMERA_BOXES",
    "DEFAULT_MARGIN_M",
    "FIXED_HEIGHT_LINKS",
    "RECOMMENDED_SAG_MARGIN_M",
    "ClearanceReport",
    "ToolBox",
    "camera_pair_box",
    "densify",
    "densify_path",
    "gripper_angle",
    "held_box",
    "move_clearance",
    "path_clearance",
    "servo_path",
    "solve_continuous",
    "straight_line",
    "tcp_world_path",
]
