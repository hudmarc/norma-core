"""2D detection box + stereo depth + camera pose -> the object in BASE (the P3 data contract).

Segmentation without a mask model: inside the (slightly shrunk) box, keep the pixels whose 3D point
is above the local table (+ min_height) and below the gripper (z < max_z), that are not in the self
mask (the jaws and fingers that hang into the cameras' view, calib/self_mask.npz), then the largest
connected patch of those. The table plane is z = 0 in BASE by definition (hand-eye calibration put
the camera in that frame); locally it is measured in a ring around the box, because stereo depth's
table error varies by up to ~1 cm across the view.

Per object: centroid (xy: median of the top band of points; z: median of all), top height
(90th percentile of z), a footprint
rectangle (min-area rect of the xy points), mean HSV and the dominant colour name.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from robot_pick import calib_path
from robot_pick.perception.detect import Box2D
from robot_pick.perception.detect.colour import COLOURS, colour_mask


@dataclass
class ObjectObs:
    label: str
    score: float
    box: tuple[float, float, float, float]  # px in the rectified left image
    centroid: np.ndarray  # (3,) m, BASE
    top_z: float  # m, BASE
    size: tuple[float, float, float]  # footprint length, width, height (m)
    yaw: float  # direction of the footprint's long axis about +Z (rad, mod pi)
    hsv_mean: tuple[float, float, float]
    colour: str | None
    n_points: int
    t: float = field(default_factory=time.time)
    points: np.ndarray | None = None  # (N,3) BASE, subsampled, for the viewer
    table_z: float = 0.0  # local table height under it (m, BASE)
    cameras: str = "L"  # which cameras' detections it came from: "L", "R" or "LR"
    flat: bool = False  # no points clearly above the table: placed on it, height not measured (FLAT_HEIGHT_M)

    def hover(self, clearance: float = 0.02) -> np.ndarray:
        """Tool point `clearance` above the object's top, over its centroid."""
        return np.array([self.centroid[0], self.centroid[1], self.top_z + clearance])

    def describe(self) -> str:
        c = self.centroid * 100
        l, w, h = (v * 100 for v in self.size)
        return (f"{self.label:18s} {self.score:4.2f}  at ({c[0]:5.1f}, {c[1]:5.1f}) cm  top {self.top_z * 100:4.1f} cm  "
                f"size {l:.1f} x {w:.1f} x {h:.1f} cm  colour {self.colour or '-':6s} cameras {self.cameras:2s} "
                f"({self.n_points} pts)" + ("  flat/low: height not measured" if self.flat else ""))


FLAT_HEIGHT_M = 0.01  # height given to an object the depth does not see above the table
ON_JAWS_FRAC = 0.6  # a box this much on the self mask or above the jaw cap is the gripper, not an object


def _on_table(box, K: np.ndarray, T_cam: np.ndarray, z: float) -> np.ndarray | None:
    """(5, 3) BASE points where the box's centre and corners' rays meet the plane at height z (None if a
    ray misses it)."""
    x0, y0, x1, y1 = box
    out = []
    for u, v in (((x0 + x1) / 2, (y0 + y1) / 2), (x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        d = T_cam[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        if d[2] > -1e-6:
            return None
        t = (z - T_cam[2, 3]) / d[2]
        out.append(T_cam[:3, 3] + t * d)
    return np.array(out)


def localize(det: Box2D, img_bgr: np.ndarray, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, *,
             table_z: float = 0.0, min_height: float = 0.005, max_z: float = 0.25, shrink: float = 0.1,
             stride: int = 2, min_points: int = 30, ignore: np.ndarray | None = None,
             camera: str = "L", baseline_m: float | None = None, why: list[str] | None = None) -> ObjectObs | None:
    """det: a box in the rectified LEFT image (camera "L") or the rectified RIGHT image (camera "R").
    All 3D comes from the one depth map, in left pixels: for a right-image box, the left pixels used are
    those whose point projects into the box in the right image (same row, u_right = u_left - disparity,
    disparity = fx * baseline / depth). img_bgr, depth, ignore and T_base_cam are always the left ones.
    ignore: (H, W) bool, left pixels never to use (the self mask: jaws and other parts of the gripper).
    Heights are measured from the local table: the median height of a ring of pixels around the box
    (the stereo depth's table error varies by up to ~1 cm across the view).
    Small, flat or "sunken" objects are never dropped: when the depth shows nothing clearly above the
    table in the box (an object a few mm tall, or one the depth reads under the table: an optical
    effect, the object is on it), the object is placed on the table from the box's own depth points or,
    with none, from where the box's rays meet the table, with flat=True and FLAT_HEIGHT_M. The only box
    not turned into an object is one lying on the gripper itself (self mask or above the jaw cap).
    why: a list; when no object comes out, the reason is appended to it, in words."""
    def no(reason: str) -> None:
        if why is not None:
            why.append(reason)

    cam_T = T_base_cam if camera == "L" else T_base_cam @ np.array(
        [[1, 0, 0, baseline_m or 0.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)

    def flat(pts: np.ndarray | None, table: float, colour: str | None, hsv, n: int) -> ObjectObs | None:
        """The object laid on the table: from its depth points if any, else from the box's rays."""
        if pts is None or len(pts) < 5:
            on = _on_table(det.box, K, cam_T, table)
            if on is None:
                return no("no depth in the box and its rays miss the table")
            cxy, (length, width, ang) = on[0, :2], footprint(on[1:, :2])
            sub = on
        else:
            cxy = np.median(pts[:, :2], axis=0)
            length, width, ang = footprint(pts[:, :2]) if len(pts) >= 10 else (0.01, 0.01, 0.0)
            sub = pts[:: max(1, len(pts) // 2000)]
        top = table + FLAT_HEIGHT_M
        return ObjectObs(det.label, det.score, det.box, np.array([cxy[0], cxy[1], table + FLAT_HEIGHT_M / 2]), top,
                         (max(length, 0.005), max(width, 0.005), FLAT_HEIGHT_M), ang, hsv, colour, n, points=sub,
                         table_z=table, cameras=camera, flat=True)

    H, W = depth.shape
    x0, y0, x1, y1 = det.box
    dx, dy = shrink * (x1 - x0) / 2, shrink * (y1 - y0) / 2
    bx0, by0, bx1, by1 = x0 + dx, y0 + dy, x1 - dx, y1 - dy
    v0, v1 = int(max(0, by0)), int(min(H, by1))
    if camera == "L":
        u0, u1 = int(max(0, bx0)), int(min(W, bx1))
        if u1 - u0 < 2 * stride or v1 - v0 < 2 * stride:  # tiny: on the table where its rays meet it
            return flat(None, table_z, None, (0.0, 0.0, 0.0), 0)
        v, u = np.mgrid[v0:v1:stride, u0:u1:stride]
        inside = np.ones(v.shape, bool)
        ring_box = det.box
    elif camera == "R":
        if baseline_m is None:
            raise ValueError("a right-camera box needs baseline_m")
        if bx1 - bx0 < 2 * stride or v1 - v0 < 2 * stride:
            return flat(None, table_z, None, (0.0, 0.0, 0.0), 0)
        # a point at u_left lands at u_left - disparity >= ... in the right image: scan from the box's left edge
        v, u = np.mgrid[v0:v1:stride, int(max(0, bx0)):W:stride]
        with np.errstate(divide="ignore", invalid="ignore"):
            u_right = u - K[0, 0] * baseline_m / depth[v, u]
        inside = np.isfinite(u_right) & (u_right >= bx0) & (u_right < bx1)
        if inside.sum() < min_points:  # too little depth maps into it: on the table, from the right camera's rays
            return flat(None, table_z, None, (0.0, 0.0, 0.0), int(inside.sum()))
        cols = u[inside]
        ring_box = (float(cols.min()), y0, float(cols.max()), y1)  # the same region, in left pixels
    else:
        raise ValueError(f"camera {camera!r}: L or R")
    table = local_table_z(ring_box, depth, K, T_base_cam, table_z=table_z, ignore=ignore)
    P, has_depth = _base_points(u, v, depth, K, T_base_cam)
    masked = ignore[v, u] if ignore is not None else np.zeros(v.shape, bool)
    ok = has_depth & ~masked
    low, high = P[..., 2] <= table + min_height, P[..., 2] >= max_z
    keep = inside & ok & ~low & ~high
    m = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n >= 2 else 0
    sel = lab == best if best else np.zeros(v.shape, bool)
    if sel.sum() < min_points:
        c = lambda a: int((inside & a).sum())  # noqa: E731
        counts = (f"{c(np.ones(v.shape, bool))} pixels sampled: {c(~has_depth)} no depth, {c(has_depth & masked)} self mask, "
                  f"{c(ok & low)} not {min_height * 1000:.0f} mm above the table (z {table * 100:.1f} cm here), "
                  f"{c(ok & high)} above the height cap (z {max_z * 100:.1f} cm)")
        if c(masked | (has_depth & high)) > ON_JAWS_FRAC * max(c(np.ones(v.shape, bool)), 1):
            return no(counts + ": the box is on the gripper itself")
        # Nothing clearly above the table: small, flat, or read "under" it. Still an object, laid on the table.
        on = inside & ok & ~high
        colour, hsv = None, (0.0, 0.0, 0.0)
        if on.sum() >= 5:
            patch = img_bgr[v[on], u[on]].reshape(-1, 1, 3)
            colour = next((name for name in COLOURS if float((colour_mask(patch, name) > 0).mean()) > 0.3), None)
            hsv = tuple(_circular_hsv_mean(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)))
        return flat(P[on] if on.sum() >= 5 else None, table, colour, hsv, int(on.sum()))
    pts = P[sel]
    top = float(np.percentile(pts[:, 2], 90))
    # xy from the top band only: the camera also sees the side facing it, which would pull the
    # centre toward the camera (6 mm for a 3 cm cube in the test scene; with the band, 2-3 mm)
    band = pts[pts[:, 2] >= top - max(0.005, 0.2 * (top - table))]
    cxy = np.median((band if len(band) >= 10 else pts)[:, :2], axis=0)
    length, width, ang = footprint(pts[:, :2])
    centroid = np.array([cxy[0], cxy[1], float(np.median(pts[:, 2]))])
    # colour from the (left) image pixels of the patch
    patch = img_bgr[v[sel], u[sel]].reshape(-1, 1, 3)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    colour, best_frac = None, 0.3  # needs 30 % of the pixels
    for name in COLOURS:
        frac = float((colour_mask(patch, name) > 0).mean())
        if frac > best_frac:
            colour, best_frac = name, frac
    sub = pts[:: max(1, len(pts) // 2000)]
    return ObjectObs(det.label, det.score, det.box, centroid, top, (length, width, top - table),
                     ang, tuple(_circular_hsv_mean(hsv)), colour, int(sel.sum()), points=sub,
                     table_z=table, cameras=camera)


def merge_views(obs: list[ObjectObs], radius: float = 0.03, same_place: float = 0.015,
                prefer: list[str] = ()) -> tuple[list[ObjectObs], list[int]]:
    """One object per physical thing seen by either camera: observations of the same thing ("ball" and
    "red ball" alike; colours, where measured, must agree) whose centroids are within `radius` (xy) are merged,
    and so are any two within `same_place`, whatever each camera called it (one camera's "toy" is the other's
    "ball"). The name kept is the one earliest in `prefer` (the prompts, the operator's words first), then
    the higher score. The merged one keeps the geometry of the sighting
    with more 3D points, the higher score, and every camera that saw it ("LR"). Returns the merged list
    and, for each input, the index of its merged object."""
    order = sorted(range(len(obs)), key=lambda i: -obs[i].score)
    merged: list[ObjectObs] = []
    where = [0] * len(obs)
    for i in order:
        o = obs[i]
        def near(m):
            d = float(np.hypot(*(m.centroid[:2] - o.centroid[:2])))
            return (d < radius and _same_kind(m, o)) or (d < same_place and not (m.colour and o.colour and m.colour != o.colour))

        j = next((k for k, m in enumerate(merged) if near(m)), None)
        if j is None:
            merged.append(replace(o))
            where[i] = len(merged) - 1
            continue
        m = merged[j]
        base = o if o.n_points > m.n_points else m
        cams = "".join(c for c in "LR" if c in m.cameras + o.cameras)
        rank = {p: i for i, p in reversed(list(enumerate(prefer)))}
        label = min((m.label, o.label), key=lambda lb: (rank.get(lb, len(rank)), lb != m.label))
        merged[j] = replace(base, label=label, score=max(m.score, o.score), cameras=cams)
        where[i] = j
    return merged, where


def _same_kind(a: ObjectObs, b: ObjectObs) -> bool:
    from robot_pick.perception.detect import split_query

    if a.colour and b.colour and a.colour != b.colour:
        return False
    return a.label == b.label or split_query(a.label)[1] == split_query(b.label)[1]


def footprint(xy: np.ndarray) -> tuple[float, float, float]:
    """(length, width, long-axis angle) of a set of table points: principal axes, extents from the
    2nd-98th percentiles (robust to stray depth points)."""
    c = xy - np.median(xy, axis=0)
    w, V = np.linalg.eigh(np.cov(c.T))
    major = V[:, int(np.argmax(w))]
    minor = np.array([-major[1], major[0]])
    span = lambda a: float(np.diff(np.percentile(c @ a, [2, 98]))[0])
    return span(major), span(minor), float(math.atan2(major[1], major[0]))


def _base_points(u, v, depth, K, T_base_cam, ignore=None):
    """BASE points (..., 3) for pixel grids u, v, and which are usable."""
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0.02) & (z < 1.0)
    if ignore is not None:
        ok &= ~ignore[v, u]
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    return X @ T_base_cam[:3, :3].T + T_base_cam[:3, 3], ok


def local_table_z(box, depth, K, T_base_cam, *, table_z: float = 0.0, ring: float = 0.3, min_ring_px: int = 25,
                  stride: int = 4, ignore=None, max_offset: float = 0.015) -> float:
    """Median BASE height of a ring of pixels around the box (things more than 2 cm up excluded);
    table_z when the ring has too few valid pixels. Clamped to table_z +- max_offset."""
    H, W = depth.shape
    x0, y0, x1, y1 = box
    rx, ry = max(min_ring_px, ring * (x1 - x0)), max(min_ring_px, ring * (y1 - y0))
    X0, Y0, X1, Y1 = int(max(0, x0 - rx)), int(max(0, y0 - ry)), int(min(W, x1 + rx)), int(min(H, y1 + ry))
    v, u = np.mgrid[Y0:Y1:stride, X0:X1:stride]
    outside = (u < x0) | (u >= x1) | (v < y0) | (v >= y1)
    P, ok = _base_points(u, v, depth, K, T_base_cam, ignore)
    z = P[..., 2][ok & outside]
    z = z[np.abs(z - table_z) < 0.02]
    if len(z) < 30:
        return table_z
    return float(np.clip(np.median(z), table_z - max_offset, table_z + max_offset))


def self_mask_file() -> Path:  # the active robot's (config robots.<name>.calib_dir)
    return calib_path("self_mask.npz")


def build_self_mask(frames: list[tuple[np.ndarray, np.ndarray]], K: np.ndarray, *, above_m: float = 0.012,
                    dilate_px: int = 31) -> np.ndarray:
    """frames: (depth, T_base_cam) taken over a clear table. A pixel is masked when, in any frame, it
    reads more than `above_m` over the table: that is the gripper (jaws, fingers) seen by its own
    cameras, or depth that cannot be trusted there. Dilated to cover the edges."""
    H, W = frames[0][0].shape
    v, u = np.mgrid[0:H, 0:W]
    mask = np.zeros((H, W), bool)
    for depth, T_bc in frames:
        P, ok = _base_points(u, v, depth, K, T_bc)
        mask |= ok & (P[..., 2] > above_m)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.dilate(mask, k).astype(bool)


def save_self_mask(mask: np.ndarray, gripper: float, path: Path | None = None) -> None:
    path = path or self_mask_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mask=mask, gripper=gripper)


def load_self_mask(path: Path | None = None) -> tuple[np.ndarray | None, float | None]:
    path = path or self_mask_file()
    if not path.is_file():
        return None, None
    z = np.load(path)
    return z["mask"].astype(bool), float(z["gripper"])


def _circular_hsv_mean(hsv: np.ndarray) -> np.ndarray:
    """Mean HSV with hue averaged on the circle (OpenCV hue 0..179), so reds do not average to cyan."""
    a = hsv[:, 0] * (2 * math.pi / 180)
    h = (math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180
    return np.array([h, hsv[:, 1].mean(), hsv[:, 2].mean()]).round(1)


def project(p_base: np.ndarray, T_base_cam: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, float]:
    """BASE point -> (pixel (u, v), depth along the camera axis)."""
    q = np.linalg.inv(T_base_cam) @ np.r_[p_base, 1.0]
    return (K @ (q[:3] / q[2]))[:2], float(q[2])


def should_be_visible(p_base: np.ndarray, T_base_cam: np.ndarray, K: np.ndarray, depth: np.ndarray,
                      margin_px: int = 60, occlusion_m: float = 0.02) -> bool:
    """True when a remembered object at p_base is inside this view and not hidden behind something
    nearer the camera (then not seeing it is evidence that it moved or is gone)."""
    (u, v), d = project(p_base, T_base_cam, K)
    H, W = depth.shape
    if d <= 0.02 or not (margin_px <= u < W - margin_px and margin_px <= v < H - margin_px):
        return False
    seen = depth[int(v), int(u)]
    return bool(np.isfinite(seen) and seen > d - occlusion_m)


def table_footprint(T_base_cam: np.ndarray, K: np.ndarray, shape: tuple[int, int], table_z: float = 0.0) -> np.ndarray:
    """(4,2) BASE xy where the image corners' rays meet the table (NaN where a ray misses it)."""
    H, W = shape
    out = []
    for u, v in ((0, 0), (W, 0), (W, H), (0, H)):
        ray = T_base_cam[:3, :3] @ np.linalg.inv(K) @ np.array([u, v, 1.0])
        o = T_base_cam[:3, 3]
        t = (table_z - o[2]) / ray[2] if ray[2] < -1e-6 else math.nan
        out.append(o[:2] + t * ray[:2])
    return np.array(out)


def annotate(img_bgr: np.ndarray, dets: list[Box2D], objs: list[tuple[int | None, ObjectObs | None]],
             near: list[tuple[Box2D, str]] = ()) -> np.ndarray:
    """Boxes with label/score, plus the DB id and position for the ones that were located. Green: located
    (in the DB). Red: detected but no 3D object there. Grey, thin: near misses (below the score cut or
    too big), with the reason."""
    out = img_bgr.copy()
    for det, why in near:
        x0, y0, x1, y1 = (int(v) for v in det.box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (160, 160, 160), 3)
        cv2.putText(out, f"{det.phrase or det.label} {det.score:.2f} ({why})", (x0 + 5, min(out.shape[0] - 10, y1 + 50)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (90, 90, 90), 3)
    labelled = set()  # several boxes (prompts) on one object: label it once, from its best box
    for det, (oid, o) in sorted(zip(dets, objs), key=lambda dz: -dz[0].score):
        x0, y0, x1, y1 = (int(v) for v in det.box)
        col = (0, 200, 0) if o is not None else (0, 0, 220)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 5)
        if oid is not None and oid in labelled:
            continue
        labelled.add(oid)
        txt = f"{det.label} {det.score:.2f}"
        if o is not None:
            name = o.label if o.label == det.label else f"{o.label} (seen as {det.label})"
            txt = f"#{oid} {name} {det.score:.2f}  ({o.centroid[0] * 100:.1f}, {o.centroid[1] * 100:.1f}) cm"
        cv2.putText(out, txt, (x0, max(50, y0 - 15)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4)
    return out


def draw_reach(img_bgr: np.ndarray, T_base_cam: np.ndarray, K: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Outline, on the table, the band the gripper can hover over (radius r_min..r_max from the base
    axis, x > 0): where to put things for the touch test."""
    out = img_bgr
    a = np.linspace(-math.pi / 2, math.pi / 2, 90)
    for r in (r_min, r_max):
        pts = []
        for ang in a:
            (u, v), d = project(np.array([r * math.cos(ang), r * math.sin(ang), 0.0]), T_base_cam, K)
            if d > 0 and -2000 < u < 4000 and -2000 < v < 4000:
                pts.append((int(u), int(v)))
        if len(pts) > 1:
            cv2.polylines(out, [np.array(pts, np.int32)], False, (255, 200, 0), 3)
    return out
