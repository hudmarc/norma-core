"""P3/P5 commands: observe the table, list the object DB, hover over an object, the touch test, pick.

  observe      stereo pair -> depth -> detect (config detect.backend) -> localize in BASE -> object DB
  objects      list the object DB
  touch        hover 2 cm above an object (DB id or a query like "red strawberry"); simulated unless --real
  touch-test   P3 acceptance, measured by the system itself (optionally also by hand, --measure)
  pick         observe, look again from straight above, grasp across the narrow side, lift

All motion goes through SafeArm. Moves to an object are "lift-over": above it at the view height
first, then straight down. Before descending, the object is observed again from straight above it
(closer, and with the arm in nearly the pose it will grasp from, so arm and calibration errors that
depend on the pose mostly cancel): the "visual correction near the target" of PLAN.md.
"""
from __future__ import annotations

import csv
import math
import subprocess
import sys
import time

import numpy as np

from robot_pick import ROOT
from robot_pick.app import viz_demo as vd  # Rerun demo panel/plots: every call is a no-op without --rerun
from robot_pick.app import emotes  # the second arm's nod/shake/celebrate (config emotes.enabled; never raises)
from robot_pick.app import voice  # spoken status (config voice:): every call queues a phrase, never blocks or raises

LIVE_PORT = 8073
TOUCH_CSV = ROOT / "data" / "touch_test.csv"
PICK_CSV = ROOT / "data" / "picks.csv"


def _yaw(cfg: dict) -> float:
    return float(cfg["poses"]["view"][3])


def _small_on_table(cfg: dict, det, img, depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray, cam: str = "L",
                    baseline_m: float = 0.0):
    """A detection too small for the depth map (a 1 cm berry from 20 cm up covers a few depth pixels): put it
    where the ray through its box centre meets the table at a small fruit's half height. Only for small boxes
    whose measured depth (where there is any) agrees with the table there, so a logo on a cup's side does not
    become a phantom berry. The pick's close look from above then measures it properly."""
    from robot_pick.perception.objects import ObjectObs

    sm = cfg["detect"].get("small_on_table", {}) or {}
    if not sm.get("enabled", True):
        return None
    H, W = depth.shape
    x0, y0, x1, y1 = det.box
    if max(x1 - x0, y1 - y0) > sm.get("max_box_px", 14):
        return None
    h = sm.get("height_m", 0.009)
    u, v = (x0 + x1) / 2, (y0 + y1) / 2
    R = T_bc[:3, :3]
    o = T_bc[:3, 3] + (R @ np.array([baseline_m, 0.0, 0.0]) if cam == "R" else 0.0)  # rectified right = left + baseline
    ray = R @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    if ray[2] > -1e-6:
        return None
    t = (h / 2 - o[2]) / ray[2]
    p = o + t * ray
    pc = R.T @ (p - T_bc[:3, 3])  # the point in the LEFT camera (the depth map is in left pixels)
    ul, vl = (K @ pc)[:2] / pc[2]
    ui, vi = int(min(W - 1, max(0, ul))), int(min(H - 1, max(0, vl)))
    patch = depth[max(0, vi - 4):vi + 5, max(0, ui - 4):ui + 5]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if patch.size and abs(float(np.median(patch)) - pc[2]) > sm.get("max_depth_disagree_m", 0.03):
        return None  # something there, but not near the table: not a small object lying on it
    fx = K[0, 0]
    size = max(x1 - x0, y1 - y0) * t / fx
    colour = None  # from the box's own pixels (a red currant must not pass for a colourless blueberry)
    try:
        from robot_pick.perception.objects import COLOURS, colour_mask

        cx0, cy0 = int(x0 + 0.25 * (x1 - x0)), int(y0 + 0.25 * (y1 - y0))
        cx1, cy1 = int(x1 - 0.25 * (x1 - x0)) + 1, int(y1 - 0.25 * (y1 - y0)) + 1
        patch = img[max(0, cy0):cy1, max(0, cx0):cx1].reshape(-1, 1, 3)
        best = 0.3
        for name in COLOURS:
            frac = float((colour_mask(patch, name) > 0).mean()) if patch.size else 0.0
            if frac > best:
                colour, best = name, frac
    except Exception:  # noqa: BLE001
        colour = None
    return ObjectObs(det.label, det.score, det.box, np.array([p[0], p[1], h / 2]), h, (size, size, h), 0.0,
                     (0.0, 0.0, 0.0), colour, 0, table_z=0.0, cameras=cam)


class Scene:
    """Cameras + depth + detector + object DB + the arm's pose: one observation at a time."""

    def __init__(self, cfg: dict, *, backend: str | None = None, live: bool = True, rerun: bool = False,
                 progress=None):
        """progress(stage, note=None): called as each loading stage starts (app/models.py LoadProgress.stage)."""
        from robot_pick.arm.driver import RealArm
        from robot_pick.memory.db import ObjectDB
        from robot_pick.perception.camera import StereoCamera
        from robot_pick.perception.detect import make_detector
        from robot_pick.perception.hand_eye import load_T_tool_cam
        from robot_pick.perception.stereo_depth import StereoDepth

        step = progress or (lambda name, note=None: None)
        if backend:
            cfg = {**cfg, "detect": {**cfg["detect"], "backend": backend}}
        self.cfg = cfg
        step("arm")
        api = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1")
        self.arm = RealArm(api, cfg["arm_api"]["arm_id"])  # read-only here: state() for the camera pose
        step("hand_eye")
        self.T_tool_cam = load_T_tool_cam()
        step("depth")
        self.depth = StereoDepth(cfg)
        print(f"detector: {cfg['detect']['backend']} (loading...)")
        from robot_pick.app.models import detector_cached

        cached = detector_cached(cfg, cfg["detect"]["backend"])
        step("detector", None if cached is not False else "downloading the weights first (first use)")
        self.detector = make_detector(cfg)
        step("cameras")
        self.cam = StereoCamera.from_config(cfg)
        step("memory")
        self.db = ObjectDB()
        from robot_pick.perception.objects import load_self_mask

        step("self_mask")
        self.self_mask, self.mask_gripper = load_self_mask()
        if self.self_mask is None:
            print("WARNING: no self mask (calib/self_mask.npz): the jaws may be taken for objects. Run self-mask.")
        self.server = None
        if live:
            from robot_pick.app.web import LatestImageServer

            self.server = LatestImageServer(LIVE_PORT, title="robot_pick: observe")
            print(f"last observation, annotated: http://localhost:{LIVE_PORT}")
        self.rerun = rerun
        self.last_log = None
        if rerun:
            from robot_pick.app import viz

            viz.init(cfg["viz"]["rerun_app_id"], spawn=True, save=None)
            viz.hello()
            vd.start_live(self.arm, cfg)  # the arm twin + jaw gap at <= 10 Hz into this recording (GET /arms only)

    def close(self) -> None:
        self.cam.close()

    def camera_pose(self):
        s = self.arm.state()
        return s, s.tcp @ self.T_tool_cam

    def observe(self, prompts: list[str], *, settle_s: float = 0.3) -> dict:
        import cv2

        from dataclasses import replace

        from robot_pick.perception.detect import canonical_label, nms
        from robot_pick.perception.objects import (annotate, draw_reach, localize, merge_views, should_be_visible,
                                                   table_footprint)

        time.sleep(settle_s)
        for _ in range(3):  # drop frames buffered while the arm was moving
            self.cam.read()
        s0, T_bc = self.camera_pose()
        a, b, _ = self.cam.read()
        s1, _ = self.camera_pose()
        moved = np.linalg.norm(s1.tcp[:3, 3] - s0.tcp[:3, 3])
        t0 = time.perf_counter()
        L, depth, K = self.depth.compute(a, b)
        R = self.depth.last_right
        t1 = time.perf_counter()
        images = {"L": L, "R": R}
        cams = [c[0].upper() for c in self.cfg["detect"].get("cameras", ["left", "right"])]
        min_score = self.cfg["detect"].get("min_score", 0.1)
        max_frac = self.cfg["detect"].get("max_box_frac", 0.4)  # Grounding DINO sometimes boxes the whole scene
        area = L.shape[0] * L.shape[1]
        dets: list[tuple[str, object]] = []  # (camera, Box2D)
        near: dict[str, list] = {"L": [], "R": []}  # (Box2D, why) near misses, for the picture and the log
        det_ms = {}
        for cam in cams:
            td = time.perf_counter()
            found = nms([replace(d, label=canonical_label(d.label), phrase=d.phrase or d.label)
                         for d in self.detector.detect(images[cam], prompts)])
            det_ms[cam] = (time.perf_counter() - td) * 1000
            for d in found:
                if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) > max_frac * area:
                    near[cam].append((d, "too big"))
                elif d.score < min_score:
                    near[cam].append((d, f"< {min_score:.2f}"))
                else:
                    dets.append((cam, d))
            near[cam] = sorted(near[cam], key=lambda dw: -dw[0].score)[:5]
        t2 = time.perf_counter()
        max_z = s0.tcp[2, 3] - 0.01  # below the jaw tips: the jaws hang into the view
        if self.self_mask is not None and abs(s0.gripper - self.mask_gripper) > 0.15:
            print(f"  note: gripper at {s0.gripper:.2f}, the self mask was made at {self.mask_gripper:.2f}: "
                  "the jaws may be outside the mask")
        located = [localize(d, L, depth, K, T_bc, max_z=max_z, ignore=self.self_mask, camera=cam,
                            baseline_m=self.depth.rect.baseline_m) for cam, d in dets]
        for i, ((cam, d), o) in enumerate(zip(dets, located)):  # small fruit: too few depth pixels to localize
            if o is None:
                located[i] = _small_on_table(self.cfg, d, L if cam == "L" else (R if R is not None else L), depth, K, T_bc,
                                             cam, self.depth.rect.baseline_m)
        idx = [i for i, o in enumerate(located) if o is not None]
        prefer = list(dict.fromkeys(canonical_label(p) for p in prompts))
        merged, where = merge_views([located[i] for i in idx], prefer=prefer)
        ids = self.db.record(merged, should_see=lambda p: should_be_visible(p, T_bc, K, depth), camera=T_bc)
        det_obj = [None] * len(dets)  # per detection: (db id, merged object) or None
        for k, i in enumerate(idx):
            det_obj[i] = (ids[where[k]], merged[where[k]])
        pairs = list(zip(ids, merged))
        views = []
        for cam in ("L", "R"):
            sel = [i for i, (c, _) in enumerate(dets) if c == cam]
            img = annotate(images[cam], [dets[i][1] for i in sel], [det_obj[i] or (None, None) for i in sel],
                           near=near[cam])
            if cam == "L":
                draw_reach(img, T_bc, K, *self.cfg["touch"]["reach_r_m"])
            cv2.putText(img, "LEFT" if cam == "L" else "RIGHT" + ("" if "R" in cams else " (not searched)"),
                        (30, img.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5)
            views.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        both = np.hstack(views)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        lines = [f"{time.strftime('%H:%M:%S')}  {self.cfg['detect']['backend']}  min score {min_score:.2f}  "
                 f"prompts: {', '.join(prompts)}",
                 "green = object stored   red = detected, no 3D object there   grey = near miss (reason)"]
        scale = both.shape[1] / 1920
        bar = np.zeros((int(70 * scale) + 10, both.shape[1], 3), np.uint8)
        for k, line in enumerate(lines):
            cv2.putText(bar, line[:110], (10, int((28 + 34 * k) * scale) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 * scale, (255, 255, 255), max(1, int(2 * scale)))
        both = np.vstack([bar, both])
        frame_dir = ROOT / "data" / "observations"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame = frame_dir / f"observe_{stamp}.jpg"
        cv2.imwrite(str(frame), both)
        cv2.imwrite(str(ROOT / "data" / "observe_last.jpg"), both)
        from robot_pick.perception.views import anaglyph, depth_colour

        half = dict(fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        depth_img = ROOT / "data" / "depth_last.jpg"  # latest only: these are for looking, not keeping
        stereo_img = ROOT / "data" / "anaglyph_last.jpg"
        cv2.imwrite(str(depth_img), cv2.resize(depth_colour(depth), None, **half))
        cv2.imwrite(str(stereo_img), cv2.resize(anaglyph(L, R), None, **half))
        if self.server:
            self.server.update(both)
        self.last_log = (L, depth, K, T_bc, pairs)  # for a Rerun viewer opened later
        if self.rerun:
            self._log_rerun(L, depth, K, T_bc, pairs, both=both, dets=dets)
        return {"image": L, "right": R, "depth": depth, "K": K, "T_base_cam": T_bc, "tool": s0.tcp,
                "detections": [(cam, d, o) for (cam, d), o in zip(dets, det_obj)], "cameras": cams,
                "near": near, "min_score": min_score, "frame": frame, "depth_image": depth_img,
                "anaglyph_image": stereo_img,
                "objects": pairs, "footprint": table_footprint(T_bc, K, depth.shape), "moved_m": moved,
                "ms": {"depth": (t1 - t0) * 1000, "detect": (t2 - t1) * 1000, **{f"detect_{c}": v for c, v in det_ms.items()}}}

    def _log_rerun(self, L, depth, K, T_bc, pairs, both=None, dets=None) -> None:
        import cv2
        import rerun as rr

        from robot_pick.perception.cloud import depth_to_points, transform, voxel_downsample

        pts, cols = depth_to_points(depth, K, cv2.cvtColor(L, cv2.COLOR_BGR2RGB), stride=4, z_max=0.5)
        pts, cols = voxel_downsample(transform(pts, T_bc), cols, 0.003)
        rr.log("world/scene", rr.Points3D(pts, colors=cols, radii=0.0015))
        rr.log("world/camera", rr.Transform3D(translation=T_bc[:3, 3], mat3x3=T_bc[:3, :3]))
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=K, resolution=[L.shape[1], L.shape[0]]))
        rr.log("world/camera/image", rr.Image(cv2.cvtColor(L, cv2.COLOR_BGR2RGB)))
        # the depth map itself (metres, left camera): Rerun shows it as an image and back-projects it in 3D
        d = np.where(np.isfinite(depth) & (depth > 0) & (depth < 0.6), depth, 0).astype(np.float32)
        rr.log("world/camera/image/depth", rr.DepthImage(d, meter=1.0))
        from robot_pick.perception.views import depth_colour

        rr.log("views/depth", rr.Image(cv2.cvtColor(depth_colour(depth), cv2.COLOR_BGR2RGB)))
        # the vision model's output: its boxes on the left image, and the annotated left|right frame
        if dets:
            left = [d_ for c, d_ in dets if c == "L"]
            if left:
                rr.log("world/camera/image/detections", rr.Boxes2D(
                    array=[list(d_.box) for d_ in left], array_format=rr.Box2DFormat.XYXY,
                    labels=[f"{d_.phrase or d_.label} {d_.score:.2f}" for d_ in left]))
            else:
                rr.log("world/camera/image/detections", rr.Clear(recursive=False))
        if both is not None:
            rr.log("views/detections", rr.Image(cv2.cvtColor(both, cv2.COLOR_BGR2RGB)))
        objs = [(i, o) for i, o in pairs if o is not None]
        if objs:
            rr.log("world/objects", rr.Boxes3D(
                centers=[[o.centroid[0], o.centroid[1], o.top_z / 2] for _, o in objs],
                half_sizes=[[o.size[0] / 2, o.size[1] / 2, max(o.size[2], 0.002) / 2] for _, o in objs],
                rotation_axis_angles=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=o.yaw) for _, o in objs],
                labels=[f"#{i} {o.label}" for i, o in objs]))
            vd.objects(objs)  # coloured by fruit, the target marked


def print_observation(r: dict) -> None:
    fp = r["footprint"] * 100
    per_cam = ", ".join(f"{c} {r['ms'][f'detect_{c}']:.0f}" for c in r["cameras"])
    print(f"camera sees the table between ({', '.join(f'({x:.0f}, {y:.0f})' for x, y in fp)}) cm   "
          f"depth {r['ms']['depth']:.0f} ms, detect {r['ms']['detect']:.0f} ms ({per_cam})")
    if r["moved_m"] > 0.002:
        print(f"  WARNING: the arm moved {r['moved_m'] * 1000:.0f} mm during the capture")
    n = {c: sum(1 for cam, _, _ in r["detections"] if cam == c) for c in r["cameras"]}
    print("  detections: " + ", ".join(f"{'left' if c == 'L' else 'right'} {n[c]}" for c in r["cameras"])
          + f" -> {len(r['objects'])} objects after merging")
    for oid, o in r["objects"]:
        print(f"  #{oid:<3d} {o.describe()}")
    if not r["objects"]:
        best = sorted(((d, why, c) for c in r["cameras"] for d, why in r["near"][c]), key=lambda t: -t[0].score)[:3]
        if best:
            print("  nearest misses: " + ", ".join(f"{'left' if c == 'L' else 'right'} {d.phrase or d.label} "
                                                   f"{d.score:.2f} ({why})" for d, why, c in best))
        else:
            print("  the detector returned nothing at all for these prompts")
    for cam, d, o in r["detections"]:
        if o is None:
            print(f"  ({'left' if cam == 'L' else 'right'}) {d.label} {d.score:.2f} box {[int(v) for v in d.box]}: "
                  "no 3D points above the table (flat, on the jaws, or no depth there), not stored")
    print(f"  frame: {r['frame']}")


def _prompts(cfg: dict, extra: list[str] | None) -> list[str]:
    return list(dict.fromkeys([*(extra or []), *cfg["detect"].get("prompts", [])]))


def _safe(cfg: dict, real: bool):
    from robot_pick.arm.driver import RealArm, SimArm
    from robot_pick.arm.safety import SafeArm
    from robot_pick.kin.urdf_model import RobotModel

    api, arm_id = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), cfg["arm_api"]["arm_id"]
    model = RobotModel.from_api(api.rsplit("/api/", 1)[0])
    arm = RealArm(api, arm_id) if real else SimArm(api, arm_id, model)
    return SafeArm(arm, model, cfg, real=real)


def go_view(cfg: dict, safe) -> dict:
    from robot_pick.arm.driver import down

    look = cfg["poses"].get("look")
    if isinstance(look, dict):  # observe from the high look pose; `view` stays the travel / close-look height
        target = np.radians(look["joints_deg"])
        q = np.asarray(safe.arm.state().q[:7], float)
        if abs(target[6] - q[6]) > math.radians(100):  # SafeArm refuses > 120 deg of wrist turn in one move:
            mid = q.copy()                              # turn the wrist halfway first, where the arm is
            mid[6] = q[6] + (target[6] - q[6]) / 2
            r = safe.move_to_joints(mid, label="turn the wrist halfway")
            if not r.get("ok"):
                return r
        return safe.move_to_joints(target, label="look")
    x, y, z, yaw = cfg["poses"]["view"]
    return safe.move_to(down(x, y, z, yaw), label="view")


def hover_over(cfg: dict, safe, xyz_top: np.ndarray, clearance: float = 0.02) -> dict:
    """Lift-over: above the object at the view height, then down to `clearance` above its top."""
    from robot_pick.arm.driver import down

    yaw = _yaw(cfg)
    x, y, top = xyz_top
    z_travel = max(cfg["poses"]["view"][2], top + clearance)
    r = safe.move_to(down(x, y, z_travel, yaw), label="above the object")
    if not r.get("ok"):
        return r
    return safe.move_to(down(x, y, top + clearance, yaw), label=f"hover {clearance * 100:.0f} cm above it")


def lift(cfg: dict, safe, yaw: float | None = None) -> dict:
    """Straight up to view height. yaw: keep the jaws turned this way (default: the config's). Pass the
    grasp's yaw when the jaws may be down around an object: turning the wrist there sweeps it away."""
    from robot_pick.arm.driver import down

    T = safe.arm.state().tcp
    return safe.move_to(_pose(T[0, 3], T[1, 3], cfg["poses"]["view"][2], _yaw(cfg) if yaw is None else yaw), label="lift")


def gripper_load(cfg: dict, window: float = 0.2) -> list[int]:
    """Motor-8 (gripper) load readings of the last `window` s from the telemetry log (the arm API does not
    report load). Signed, 0.1 % units, > 0 = pushing closed. [] when the log is stale or missing."""
    import json as _json
    import os as _os

    from robot_pick import ROOT

    path = ROOT / cfg["grasp"].get("telemetry_jsonl", "")
    if not cfg["grasp"].get("telemetry_jsonl") or not path.is_file():
        return []
    size = _os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - 300_000))
        lines = f.read().decode(errors="ignore").splitlines()[1:]
    now, out = time.time(), []
    for line in reversed(lines):
        try:
            r = _json.loads(line)
        except ValueError:
            continue
        if r.get("type") != "servo":
            continue
        if r["t"] < now - window:
            break
        out += [m["load"] for m in r["m"] if m["id"] == 8 and "load" in m]
    return out


def grip_load_pct(g: dict, query: str | None, key: str = "grip_load_pct", default: float = 8.0) -> float:
    """A grip force cap for this object from config grasp.<key> (per object name, else `default`)."""
    table = g.get(key, {}) or {}
    if not isinstance(table, dict):
        return float(table)
    q = (query or "").lower()
    for name, pct in table.items():
        if name != "default" and name in q:
            return float(pct)
    return float(table.get("default", default))


def close_with_force(safe, g: dict, query: str | None, width_m: float | None = None) -> dict:
    """Close slowly with the gripper servo's torque capped: the jaws stop wherever the object pushes back that
    hard, whatever its size (operator 2026-12-06: force, not distance). Two phases (operator's rule): the
    approach cap (jaw friction needs ~8 % to move freely) down to `grip_switch_mm` apart, then the lower fine
    cap for small objects (a blueberry was marked at 8 %). Free air: 40 -> 25 mm at 8 % in 2.4 s, 25 -> 4 mm
    at 6 % in 4.8 s."""
    pct = grip_load_pct(g, query)
    fine = grip_load_pct(g, query, "grip_fine_load_pct", 6.0)
    switch = g.get("grip_switch_mm", 25) / g["max_open_mm"]
    speed = g.get("close_speed_fraction", 0.10)
    if width_m:  # quickly to just wider than the object (no contact yet): the force-capped part stays the same
        pre = (width_m * 1000 + g.get("preclose_margin_mm", 6)) / g["max_open_mm"]
        if safe.arm.state().gripper > pre + 0.02 and pre > switch:
            safe.gripper(min(1.0, pre))
    if safe.arm.state().gripper > switch + 0.01:
        vd.grip(cap=pct)
        r = _slow(safe, lambda: safe.gripper(switch, max_load_pct=pct), speed)
        if not r.get("ok") or r.get("status") == "stalled":  # touched before the switch gap: hold at the approach cap
            print(f"  closed with the grip force capped at {pct:.0f} % (touched above {switch * g['max_open_mm']:.0f} mm): {r.get('status')}")
            return r
    floor_mm = grip_load_pct(g, query, "grip_min_gap_mm", 0.0)  # soft small fruit: never closer than this
    goal = max(g.get("close_frac", 0.08), floor_mm / g["max_open_mm"])
    vd.grip(cap=fine)
    r = _slow(safe, lambda: safe.gripper(goal, max_load_pct=fine), speed)
    # reaching the floor gap (not stopped by contact first) = nothing between the jaws (2026-12-06: the jaws dragged
    # over the table, reached the 8 mm floor empty and read 8 mm as "holding")
    PICK_CONTEXT["closed_on_floor"] = bool(floor_mm) and r.get("status") == "reached"
    loads = gripper_load({"grasp": g}, 0.3)
    load = sorted(loads)[len(loads) // 2] / 10 if loads else float("nan")
    vd.grip(load=load)
    print(f"  closed: {pct:.0f} % down to {switch * g['max_open_mm']:.0f} mm, then {fine:.0f} %"
          + (f" but no closer than {floor_mm:.1f} mm" if floor_mm else "") + f": {r.get('status')}, "
          f"jaws {safe.arm.state().gripper * g['max_open_mm']:.1f} mm, load {load:.1f} %")
    return r


def close_gently(safe, g: dict, start: float, cfg: dict | None = None) -> dict:
    """Close in small steps from `start`; stop at the first touch and ease off to a light hold.

    Touch = the gripper servo's settled load rises above its free-air level (2026-12-06 probe: 20-32, max 44,
    in 0.1 %; pushing on a strawberry: > 200), or the jaws stay short of the step's goal. A soft fruit gives
    way instead of blocking the jaws, so position alone walks through it: one close to 0.0 at the 50 % torque
    limit crushed a strawberry (contact at ~18 mm, squeezed to 3 mm). Refuses to close without load data."""
    cfg = cfg or {"grasp": g}
    step, lag = g.get("close_step_frac", 0.02), g.get("contact_lag_frac", 0.012)
    floor, ease = g.get("close_frac", 0.08), g.get("hold_squeeze_frac", 0.01)
    limit = g.get("contact_load", 70)
    if not gripper_load(cfg, 1.0):
        return {"ok": False, "status": "blocked", "problems": ["no gripper load data (telemetry logger not running?)"]}
    goal = start
    r = safe.gripper(goal)
    while r.get("ok") and goal > floor:
        goal = max(floor, goal - step)
        r = safe.gripper(goal)
        time.sleep(0.15)
        now = safe.arm.state().gripper
        loads = gripper_load(cfg, 0.15)
        load = sorted(loads)[len(loads) // 2] if loads else 0
        if r.get("status") == "stalled" or now - goal > lag or load > limit:
            h = safe.gripper(min(start, now + ease) if ease < 0 else max(floor, now - ease))
            print(f"  touch at {now * g['max_open_mm']:.1f} mm (load {load / 10:.1f} %, goal {goal * g['max_open_mm']:.1f} mm): "
                  f"holding {ease * g['max_open_mm']:.1f} mm inside it")
            return {**h, "contact_frac": now, "contact_load": load}
    return r


def _rim_centre(obs, radius: float):
    """The centre of a round container from its measured points: least-squares circle of the KNOWN radius through
    the points near the top (the rim and the upper wall). The plain centroid leans toward the side the cameras
    see (operator 2026-12-06: fruit released at the edge of the cup, not its centre). None if too few points."""
    P = getattr(obs, "points", None)
    if P is None or len(P) < 30:
        return None
    top = float(np.percentile(P[:, 2], 95))
    R = P[P[:, 2] > top - 0.02][:, :2]
    if len(R) < 20:
        return None
    c = R.mean(axis=0)
    for _ in range(50):  # Gauss-Newton on sum (|p - c| - r)^2 with r fixed
        d = R - c
        n = np.linalg.norm(d, axis=1) + 1e-9
        res = n - radius
        J = -d / n[:, None]
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-5:
            break
    if np.linalg.norm(c - obs.centroid[:2]) > 1.5 * radius:
        return None  # did not converge to anything sensible
    return c


def _container_from_2d(cfg: dict, r: dict, name: str):
    """A container the detector boxes but depth cannot localize (transparent): its centre where the ray through
    the box centre meets its known half height (config into.known_containers.<name>: height_m, diameter_m)."""
    from robot_pick.perception.objects import ObjectObs

    known = (cfg.get("into", {}).get("known_containers") or {}).get(name)
    if not known:
        return None
    dets = [(cam, d) for cam, d, _ in r.get("detections", []) if name in (d.phrase or d.label)]
    if not dets:
        return None
    cam, d = max(dets, key=lambda cd: cd[1].score)
    T_bc, K = r["T_base_cam"], r["K"]
    R = T_bc[:3, :3]
    base = 0.0
    if cam == "R":
        from robot_pick.perception.stereo_calib import Rectifier

        base = Rectifier.load().baseline_m
    o = T_bc[:3, 3] + R @ np.array([base, 0.0, 0.0])
    u, v = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
    ray = R @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    if ray[2] > -1e-6:
        return None
    h, dia = float(known["height_m"]), float(known["diameter_m"])
    p = o + (h / 2 - o[2]) / ray[2] * ray
    obs = ObjectObs(name, d.score, d.box, np.array([p[0], p[1], h / 2]), h, (dia, dia, h), 0.0, (0.0, 0.0, 0.0),
                    None, 0, table_z=0.0, cameras=cam)
    print(f"  {name}: depth cannot see it (transparent?): from the detector's box and its known size "
          f"({dia * 100:.1f} cm across, {h * 100:.1f} cm high): centre ({p[0] * 100:.1f}, {p[1] * 100:.1f}) cm")
    return obs


def _too_tall(cfg: dict, container) -> bool:
    into = cfg.get("into", {})
    return container.top_z + into.get("held_hang_m", 0.012) + into.get("rim_clear_m", 0.01) > into.get("max_tool_z_m", 0.075)


def _posture_table(sim) -> dict:
    """Every upright release posture [J1 = J3 = J5 = J7 = 0; J2, J4, J6 on a fine grid within the 5 deg margins] with
    its jaw-tip height, reach, tilt and bearing offset. Depends on the arm model only: computed once (~9 s) and
    cached in data/release_postures.npz."""
    import itertools

    if "postures" in _SIM:
        return _SIM["postures"]
    from robot_pick import ROOT

    path = ROOT / "data" / "release_postures.npz"
    if path.is_file():
        d = dict(np.load(path))
        _SIM["postures"] = d
        return d
    lim = sim.model.limits()
    m = math.radians(5)
    rows = []
    for j2, j4, j6 in itertools.product(np.arange(-80, 0.1, 2.5), np.arange(-30, 90.1, 2.5), np.arange(0, 96.1, 2.0)):
        q = np.radians([0.0, j2, 0.0, j4, 0.0, j6, 0.0])
        if np.any(q < lim[:7, 0] + m) or np.any(q > lim[:7, 1] - m):
            continue
        T = sim.model.tcp(np.r_[q, 0.5])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -T[2, 1]))))
        rows.append((T[2, 3], math.hypot(T[0, 3], T[1, 3]), tilt, math.atan2(T[1, 3], T[0, 3]), *q))
    a = np.array(rows)
    d = {"z": a[:, 0], "r": a[:, 1], "tilt": a[:, 2], "off": a[:, 3], "q": a[:, 4:11]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    _SIM["postures"] = d
    return d


def local_cup(cfg: dict, scene, container):
    """Where is the container's rim really, seen from right above where we think it is? Depth only (~1 s): the 3D
    points at rim height within 4 cm of the expected rim, fitted with a circle of the known diameter. Tolerates the
    2-4 cm the container estimate wanders between looks. Returns (centre_xy, n_points) or (None, n)."""
    from robot_pick.perception.cloud import depth_to_points, transform

    time.sleep(0.15)
    for _ in range(2):
        scene.cam.read()
    _, T_bc = scene.camera_pose()
    a, b, _ = scene.cam.read()
    L, depth, K = scene.depth.compute(a, b)
    import cv2

    pts, _ = depth_to_points(depth, K, cv2.cvtColor(L, cv2.COLOR_BGR2RGB), stride=3, z_max=0.6)
    P = transform(pts, T_bc)
    R = max(container.size[0], container.size[1]) / 2
    c0 = np.asarray(container.centroid[:2], float)
    d = np.linalg.norm(P[:, :2] - c0, axis=1)
    band = (P[:, 2] > container.top_z - 0.025) & (P[:, 2] < container.top_z + 0.012)
    sel = P[(d < R + 0.10) & band]  # wide: a cup moved up to ~10 cm still shows its rim here
    if len(sel) < cfg.get("into", {}).get("rim_min_points", 40):
        return None, len(sel)
    # global known-radius circle search (a Hough vote on a 4 mm grid +-10 cm around the remembered centre): the local
    # least-squares fit started on a partial arc of a cup moved ~8 cm landed on the wrong side of it (1.7 cm 'off',
    # the strawberry fell where the cup had been, 2026-12-06)
    xy = sel[:, :2]
    if len(xy) > 600:
        xy = xy[np.random.default_rng(0).choice(len(xy), 600, replace=False)]
    g = np.arange(-0.10, 0.1001, 0.004)
    C = np.stack(np.meshgrid(c0[0] + g, c0[1] + g), -1).reshape(-1, 2)
    dist = np.linalg.norm(C[:, None, :] - xy[None, :, :], axis=2)
    votes = (np.abs(dist - R) < 0.008).sum(axis=1)
    best = C[int(np.argmax(votes))]
    inl = sel[np.abs(np.linalg.norm(sel[:, :2] - best, axis=1) - R) < 0.012]
    if len(inl) < 20:
        return None, len(sel)
    c = best.copy()
    for _ in range(30):  # refine on the inliers
        dv = inl[:, :2] - c
        n = np.linalg.norm(dv, axis=1) + 1e-9
        step, *_ = np.linalg.lstsq(-dv / n[:, None], -(n - R), rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-5:
            break
    if np.linalg.norm(c - best) > 0.02:
        c = best
    return c, len(inl)


def rim_present(cfg: dict, scene, container) -> tuple:
    """Is the container's rim where we think it is? Depth only (~0.8 s, no detector): project points of the rim
    circle (known diameter, at rim height) into the left camera and compare the measured depth there with the
    expected one. Done from right over the container, just before letting go (operator 2026-12-06: go to the
    remembered spot; only if the cup is not there, scan for it)."""
    time.sleep(0.15)
    for _ in range(2):  # frames buffered while moving
        scene.cam.read()
    _, T_bc = scene.camera_pose()
    a, b, _ = scene.cam.read()
    L, depth, K = scene.depth.compute(a, b)
    vd.frame(L, depth, K, T_bc)  # the look over the cup before letting go, in the camera panels
    H, W = depth.shape
    T_cb = np.linalg.inv(T_bc)
    R = 0.95 * max(container.size[0], container.size[1]) / 2
    in_view = match = 0
    for th in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        p = np.array([container.centroid[0] + R * np.cos(th), container.centroid[1] + R * np.sin(th), container.top_z - 0.004])
        pc = T_cb[:3, :3] @ p + T_cb[:3, 3]
        if pc[2] <= 0.03:
            continue
        u, v = (K @ pc)[:2] / pc[2]
        if not (5 <= u < W - 5 and 5 <= v < H - 5):
            continue
        patch = depth[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3]
        patch = patch[np.isfinite(patch) & (patch > 0)]
        if not patch.size:
            continue
        in_view += 1
        if abs(float(np.median(patch)) - pc[2]) < cfg.get("into", {}).get("rim_depth_tol_m", 0.015):
            match += 1
    ok = in_view >= 6 and match >= max(4, 0.35 * in_view)
    return ok, f"{match}/{in_view} rim points at the expected depth"


def _known_container(cfg: dict, obs, name: str):
    """A container sighting with its known size (config into.known_containers) and a rim-circle-fitted centre."""
    import copy

    known = (cfg.get("into", {}).get("known_containers") or {}).get(name)
    c = copy.copy(obs)
    if known:
        h, dia = float(known["height_m"]), float(known["diameter_m"])
        fit = _rim_centre(c, dia / 2)
        if fit is not None:
            c.centroid = np.array([fit[0], fit[1], h / 2])
        c.top_z, c.size, c.yaw = h, (dia, dia, h), 0.0
    return c


def find_container(cfg: dict, safe, container):
    """Before letting go over a container: look at the table from the folded look posture (the wrist as it is, the
    object still held) and check the container is still where the release was planned. Moved -> its new position
    (and remembered for the rest of the task); not seen -> a quick swipe to find it; still not found -> None.
    (Operator 2026-12-06: check the cup is there before dropping; adjust if moved; scan if it cannot be seen.)"""
    scene, name = PICK_CONTEXT.get("scene"), PICK_CONTEXT.get("into_name") or "cup"
    if scene is None:
        return container
    known = (cfg.get("into", {}).get("known_containers") or {}).get(name)
    r = _slow(safe, lambda: go_view(cfg, safe), cfg.get("into", {}).get("drop_speed_fraction", 0.3))
    if not r.get("ok"):
        return None

    def candidates(objs):
        out = []
        for _, o in objs:
            if o is None or o.n_points < 1000 or max(o.size[0], o.size[1]) < 0.04:
                continue
            if known and not (0.55 * known["height_m"] <= o.top_z <= 1.3 * known["height_m"]):
                continue
            if name in o.label or o.label in (_ALIASES.get(name) or []):
                out.append(o)
        return out

    obs = scene.observe(_prompts(cfg, [name]))
    cands = candidates(obs["objects"])
    if not cands:
        print(f"  the {name} is not in view: a quick scan to find it")
        voice.event("container_lost", container=name)
        from robot_pick.app.scan import scan_field

        sw = scan_field(cfg, safe, scene, _prompts(cfg, [name]))
        cands = candidates([(so.db_id, so.obs) for so in sw.get("objects", [])])
        if not cands:
            print(f"  scan: no {name} found")
            voice.event("container_not_found", container=name)
            return None
    best = min(cands, key=lambda o: np.linalg.norm(o.centroid[:2] - container.centroid[:2]))
    new = _known_container(cfg, best, name)
    moved = float(np.linalg.norm(new.centroid[:2] - container.centroid[:2]))
    if moved < cfg.get("into", {}).get("container_moved_m", 0.02):
        print(f"  the {name} is where it was ({moved * 100:.1f} cm)")
        return container
    print(f"  the {name} moved {moved * 100:.1f} cm, to ({new.centroid[0] * 100:.1f}, {new.centroid[1] * 100:.1f}) cm: "
          "releasing over its new position")
    voice.event("container_moved", container=name, cm=moved * 100)
    PICK_CONTEXT["container"] = new
    import json as _json
    from robot_pick import ROOT

    (ROOT / "data" / f"last_{name}.json").write_text(_json.dumps({"xy": [float(new.centroid[0]), float(new.centroid[1])],
                                                                  "t": time.time()}))
    return new


def _let_go(safe, into: dict) -> dict:
    """Open the jaws to let go. 'timeout'/'stalled' are fine once the jaws are open: they rest a few steps short of
    the goal (2026-12-06: a release that had opened read as failed and the task stopped)."""
    r = safe.gripper(min(0.95, safe.arm.state().gripper + into.get("release_open_frac", 0.3)))
    if not r.get("ok") and r.get("status") in ("timeout", "stalled") and safe.arm.state().gripper > 0.8:
        return {**r, "ok": True}
    return r


def release_over_rim(cfg: dict, safe, container, _search: bool = True) -> dict:
    """A container too tall to lower into (operator 2026-12-06, the 9 cm paper cup): release with the held object
    just above the rim, from the LOWEST upright posture whose jaw tips clear it (tilted <= into.max_tilt_deg),
    so the drop is as short as the arm allows. Rise at the object's own bearing, swing only J1 over the
    container, open a little, swing away. Every move is checked in the twin first (limits, table, self, and
    the container and other objects as keep-outs)."""
    import contextlib
    import io
    import itertools

    into = cfg.get("into", {})
    sim = _sim(cfg)
    q_now = np.asarray(safe.arm.state().q, float)
    cx, cy = float(container.centroid[0]), float(container.centroid[1])
    rc, bearing = math.hypot(cx, cy), math.atan2(cy, cx)
    need = container.top_z + into.get("held_hang_m", 0.012) + into.get("drop_sag_m", 0.01) + into.get("rim_clear_m", 0.01)
    tab = _posture_table(sim)
    tol = into.get("drop_radius_tol_m", 0.006)
    sel = (tab["z"] >= need) & (np.abs(tab["r"] - rc) <= tol) & (tab["tilt"] <= into.get("max_tilt_deg", 45))
    cands = [(float(z), float(t), np.array(q, float), float(o)) for z, t, q, o in
             zip(tab["z"][sel], tab["tilt"][sel], tab["q"][sel], tab["off"][sel])]
    zmin = min((c[0] for c in cands), default=0.0)
    band = into.get("release_height_band_m", 0.015)
    # within `band` of the lowest release, the most upright jaws first: a berry let go from steeply tilted jaws rolls
    # off the lower jaw sideways (2026-12-06: a strawberry released at 42 deg hit the rim and nearly fell out)
    cands.sort(key=lambda c: (c[0] > zmin + band, round(c[1]), c[0]))
    fails: dict = {}
    keep = _keepouts(cfg, None, "out")
    ap = PICK_CONTEXT.get("approach")
    if ap is not None:  # the object being carried is not an obstacle at the spot it was picked from
        keep = [k for k in keep if not (k[0] == "box" and math.hypot(k[1] - ap[0], k[2] - ap[1]) < 0.035)]
    for z, tilt, q, off in cands[:40]:
        q[6] = q_now[6]
        q_drop, q_away = q.copy(), q.copy()
        q_drop[0], q_away[0] = bearing - off, 0.0
        # rise into the folded, upright look posture first (wrist kept): lifting straight from the low, stretched-out
        # lift into the drop posture overloaded J2 (20 % output, crawled, declared blocked 481 steps short, 2026-12-06)
        q_rise = np.radians(cfg["poses"]["look"]["joints_deg"])
        q_rise[0] = q_now[0]  # at the object's own bearing: the folded rise never sweeps past the container
        q_rise[6] = q_now[6]
        sim.arm.q = q_now.copy()
        ok = True
        for lab, qq in (("rise", q_rise), ("over the rim", q_drop)):  # (no 'away' move any more)
            q0 = sim.arm.q.copy()
            with contextlib.redirect_stdout(io.StringIO()):
                res = sim.move_to_joints(qq, label="t")
            hit = "" if not res.get("ok") else _hits(sim, _path(q0, sim.arm.q.copy()), keep)
            if not res.get("ok") or hit:
                why = f"{lab}: " + (hit or "; ".join(res.get("problems", [])) or str(res.get("status")))
                fails[why[:110]] = fails.get(why[:110], 0) + 1
                ok = False
                break
        if not ok:
            continue
        fall = z - into.get("drop_sag_m", 0.01) - into.get("held_hang_m", 0.012) - into.get("floor_m", 0.005)
        print(f"  release over the rim: tips {z * 100:.1f} cm (model), {tilt:.0f} deg tilt; rim {container.top_z * 100:.1f} cm; "
              f"the object falls ~{fall * 100:.0f} cm inside (the lowest this arm can release over this rim)")
        voice.event("dropping", container=PICK_CONTEXT.get("into_name"))
        sp = into.get("drop_speed_fraction", 0.15)
        from robot_pick.app import blend

        steps = [("up to the look posture", lambda: _slow(safe, lambda: safe.move_to_joints(q_rise, label="up to the look posture"), sp)),
                 ("over the rim", lambda: _slow(safe, lambda: safe.move_to_joints(q_drop, label="over the rim"), sp)),
                 ("let go", lambda: _let_go(safe, into)),
                 ] if not blend.enabled(cfg) else [  # blended (config motion.blend): up to the look posture -> over the rim in one motion
                 ("over the rim", lambda: blend.run(cfg, safe, "up to the look posture, over the rim", (
                     [lambda a: a.move_to_joints(q_rise, label="up to the look posture")]
                     # already there (e.g. after looking for a moved cup): a 1-deg waypoint reads as 'no progress' and HOLDs
                     if np.degrees(np.abs(q_rise[:7] - np.asarray(safe.arm.state().q[:7], float))).max() > 3.0 else []) + [
                     lambda a: a.move_to_joints(q_drop, label="over the rim")], fraction=sp)),
                 ("let go", lambda: _let_go(safe, into)),
                 ]  # no 'away' swing back to J1 0 after letting go (operator: unnecessary): the next move goes straight on
        vd.release(sim, q_now, (q_rise, q_drop), container)  # the release path and point, drawn
        for name, step in steps:
            vd.status(name)
            if name == "let go" and PICK_CONTEXT.get("scene") is not None and cfg.get("into", {}).get("rim_check", False):
                cxy, n = local_cup(cfg, PICK_CONTEXT["scene"], container)
                nm = PICK_CONTEXT.get("into_name") or "container"
                ok = cxy is not None
                if ok:
                    off = float(np.linalg.norm(cxy - container.centroid[:2]))
                    print(f"  rim seen under us ({n} points): the {nm} centre is {off * 100:.1f} cm from where we aimed")
                    if off > cfg.get("into", {}).get("moved_m", 0.035) and _search:  # moved for real (scatter is 2-3 cm)
                        print(f"  the {nm} has moved (~{off * 100:.0f} cm): looking for it")
                        found = find_container(cfg, safe, container)
                        if found is None:
                            return {"ok": False, "status": "blocked", "problems": [f"the {nm} moved and was not found"]}
                        return release_over_rim(cfg, safe, found, _search=False)
                    if off > cfg.get("into", {}).get("reaim_m", 0.01) and _search:
                        import copy

                        c2 = copy.copy(container)
                        c2.centroid = np.array([cxy[0], cxy[1], container.centroid[2]])
                        PICK_CONTEXT["container"] = c2
                        print(f"  re-aiming over ({cxy[0] * 100:.1f}, {cxy[1] * 100:.1f}) cm")
                        voice.event("container_off", container=nm, cm=off * 100)
                        return release_over_rim(cfg, safe, c2, _search=False)
                else:
                    print(f"  no rim under us ({n} points at rim height): the {nm} is not where it was")
                    voice.event("no_rim", container=nm)
                if not ok:
                    if not _search:
                        return {"ok": False, "status": "blocked", "problems": ["no rim where the container was found"]}
                    found = find_container(cfg, safe, container)
                    if found is None:
                        return {"ok": False, "status": "blocked", "problems": ["the container is not where it was and a scan did not find it"]}
                    return release_over_rim(cfg, safe, found, _search=False)
            res = step()
            if not res.get("ok"):
                return {**res, "ok": False, "status": f"stopped at '{name}': {res.get('status')}"}
        return {"ok": True, "status": f"released over the rim (fall ~{fall * 100:.0f} cm)"}
    return {"ok": False, "status": "blocked", "problems": [
        f"no checked posture puts the jaws over the rim ({container.top_z * 100:.1f} cm) {rc * 100:.1f} cm from the base "
        f"({len(cands)} candidates)", *[f"{n} x {w}" for w, n in sorted(fails.items(), key=lambda kv: -kv[1])[:3]]]}


def container_problem(cfg: dict, container) -> str:
    """Why a held object cannot be placed gently into this container ('' when it can)."""
    into = cfg.get("into", {})
    if into.get("allow_tall_drop") and _too_tall(cfg, container):
        return ""  # handled by release_over_rim
    z_carry, hang, clear = into.get("max_tool_z_m", 0.075), into.get("held_hang_m", 0.012), into.get("rim_clear_m", 0.01)
    if container.top_z + hang + clear > z_carry:
        return (f"rim {container.top_z * 100:.1f} cm high: a held object cannot be carried over it and lowered in gently "
                f"(gripper-down tips reach {z_carry * 100:.1f} cm, so the rim must be <= {(z_carry - hang - clear) * 100:.1f} cm)")
    opening = max(container.size[0], container.size[1])
    if opening < into.get("min_opening_m", 0.065):
        return f"opening ~{opening * 100:.1f} cm: too narrow for the jaws (needs {into.get('min_opening_m', 0.065) * 100:.1f} cm)"
    return ""


def put_into(cfg: dict, safe, plan, container) -> dict:
    """Place the held object gently into a container (operator 2026-12-06: delicate objects are lowered, never
    dropped): carry it at the top of the gripper-down reach (slowly), over the container's centre, lower slowly
    until it is just above the container floor (the jaws as low as when it was picked, + floor + gap), open only
    enough to let go, straight up. Refused when the rim is too high to carry the object over it, or the opening
    is too narrow for the jaws."""
    from robot_pick.arm.driver import down

    into, g = cfg.get("into", {}), cfg["grasp"]
    cx, cy = float(container.centroid[0]), float(container.centroid[1])
    z_carry = into.get("max_tool_z_m", 0.075)
    if into.get("allow_tall_drop") and _too_tall(cfg, container):
        return release_over_rim(cfg, safe, container)
    if bad := container_problem(cfg, container):
        return {"ok": False, "status": "blocked", "problems": [bad]}
    z_release = max(g["min_tip_z_m"], plan.z_grasp + into.get("floor_m", 0.005) + into.get("release_gap_m", 0.005))
    carry = into.get("carry_speed_fraction", 0.15)
    from robot_pick.app import blend

    steps = [
        ("up to carry height", lambda: _slow(safe, lambda: safe.move_to(down(plan.x, plan.y, z_carry, plan.yaw), label="up to carry height"), carry)),
        ("over the container", lambda: _slow(safe, lambda: safe.move_to(down(cx, cy, z_carry, plan.yaw), label="over the container"), carry)),
        ("lower it in", lambda: _slow(safe, lambda: safe.move_to(down(cx, cy, z_release, plan.yaw), label="lower it in"))),
        ("let go", lambda: _let_go(safe, into)),
        ("up", lambda: _slow(safe, lambda: safe.move_to(down(cx, cy, z_carry, plan.yaw), label="up"))),
    ] if not blend.enabled(cfg) else [  # blended (config motion.blend): carry in one motion; up -> look in one
        ("carry it over the container", lambda: blend.run(cfg, safe, "carry it over the container", [
            lambda a: a.move_to(down(plan.x, plan.y, z_carry, plan.yaw), label="up to carry height"),
            lambda a: a.move_to(down(cx, cy, z_carry, plan.yaw), label="over the container")], fraction=carry)),
        ("lower it in", lambda: _slow(safe, lambda: safe.move_to(down(cx, cy, z_release, plan.yaw), label="lower it in"))),
        ("let go", lambda: _let_go(safe, into)),
        ("up, back to look", lambda: blend.run(cfg, safe, "up, back to look", [
            (lambda a: a.move_to(down(cx, cy, z_carry, plan.yaw), label="up"), _SPEEDS["descent"]),
            lambda a: go_view(cfg, a)])),
    ]
    print(f"  place: carry at {z_carry * 100:.1f} cm over a {container.top_z * 100:.1f} cm rim, release with the tips at "
          f"{z_release * 100:.1f} cm (as low as at the pick + floor + gap)")
    voice.event("placing", container=PICK_CONTEXT.get("into_name"))
    for name, step in steps:
        vd.status(name)
        r = step()
        if not r.get("ok"):
            return {**r, "ok": False, "status": f"stopped at '{name}': {r.get('status')}"}
    return {"ok": True, "status": "placed in the container"}


_SPEEDS: dict = {"descent": 0.10}  # config grasp.descent_speed_fraction, set by cmd_pick


def _slow(safe, fn, fraction: float | None = None):
    """Run one move at <= `fraction` of the API's max speed (default: the descent speed, config
    grasp.descent_speed_fraction; operator 2026-12-06: first <= 10 %, then "quicker" -> 20 %)."""
    from robot_pick.arm.safety import SPEED_MAX
    fraction = _SPEEDS["descent"] if fraction is None else fraction
    old = safe.speed
    safe.speed = min(old, int(round(fraction * SPEED_MAX)))
    try:
        return fn()
    finally:
        safe.speed = old


_MAX_SIZE: dict = {}  # object name -> largest plausible footprint (m), from config detect.max_size_m
_ALIASES: dict = {}  # query noun -> other detector labels that may be it, from config detect.aliases
_MIN_SIZE: dict = {}  # object name -> smallest plausible footprint (m), from config detect.min_size_m
_TASK_ITEMS: list = []  # the nouns of a task's items (an alias is never one of them)
_MAX_TOP: dict = {}  # config detect.max_top_m: object name -> highest plausible top (m)
_COLOURS: dict = {}  # config detect.colour_of: object name -> colour it must read ('!red': must not)
_IGNORE_NEAR: dict = {}  # config detect.ignore_tall_near_xy_r: the jaws seen from look


def _pick(r: dict, query: str | None, all_: bool = False):
    """The best located observation for the query (or overall), with its DB id. all_: every match."""
    from robot_pick.perception.detect import split_query

    ig = _IGNORE_NEAR.get("xyr")
    cands = [(i, o) for i, o in r["objects"] if o is not None and not (
        ig and o.top_z > 0.04 and math.hypot(o.centroid[0] - ig[0], o.centroid[1] - ig[1]) < ig[2])]
    if query:
        colours, noun = split_query(query)
        cands = [(i, o) for i, o in cands
                 if (not noun or noun in o.label) and (not colours or o.colour is None or o.colour in colours
                                                       or colours & set(o.label.split()))]  # no colour read: unknown
        def plausible(cs):  # a 6 cm "currant" is the strawberry, a 0.6 cm "strawberry" the currant: drop them
            for name, lim in _MAX_SIZE.items():
                if name in query.lower():
                    cs = [(i, o) for i, o in cs if max(o.size[0], o.size[1]) <= lim]
            for name, lim in _MIN_SIZE.items():
                if name in query.lower():
                    cs = [(i, o) for i, o in cs if max(o.size[0], o.size[1]) >= lim]
            for name, hmax in _MAX_TOP.items():  # fruit lies low: a 6.6 cm tall "strawberry" is the cup (its red logo)
                if name in query.lower():
                    cs = [(i, o) for i, o in cs if o.top_z <= hmax]
            for name, col in _COLOURS.items():  # a currant reads red; a blueberry reads dark (no colour) or blue
                if name in query.lower():
                    if isinstance(col, list):  # allowed colours; "none" = no colour read
                        ok = {None if c == "none" else c for c in col}
                        cs = [(i, o) for i, o in cs if o.colour in ok]
                    elif col.startswith("!"):
                        cs = [(i, o) for i, o in cs if o.colour != col[1:]]
                    else:
                        cs = [(i, o) for i, o in cs if o.colour in (col, None)]
            return cs

        cands = plausible(cands)
        if not cands and noun:  # the detector's label can be another fruit's (a redcurrant seen as "strawberry")
            alias = set(_ALIASES.get(noun) or [])  # exact labels ("berry" must not match "blueberry"); sizes decide the rest
            cands = plausible([(i, o) for i, o in r["objects"] if o is not None and o.label in alias])
    if all_:
        return cands
    return max(cands, key=lambda io: io[1].score, default=(None, None))


# -- commands ------------------------------------------------------------------------------------

def cmd_observe(cfg: dict, args) -> int:
    if args.view and not args.real:
        print("--view moves the arm: add --real")
        return 1
    scene = Scene(cfg, backend=args.backend, rerun=args.rerun, live=args.watch)
    try:
        if args.view and not go_view(cfg, _safe(cfg, True)).get("ok"):
            return 1
        r = scene.observe(_prompts(cfg, args.prompt))
        print_observation(r)
        if not args.no_open and sys.platform == "darwin":
            subprocess.run(["open", str(r["frame"])], check=False)
        if args.watch:
            print("observing every few seconds; Ctrl+C stops")
            try:
                while True:
                    print_observation(scene.observe(_prompts(cfg, args.prompt), settle_s=0.0))
            except KeyboardInterrupt:
                pass
    finally:
        scene.close()
    return 0


def cmd_self_mask(cfg: dict, args) -> int:
    """Read-only. Over a clear table, mark every pixel that reads > 1.2 cm up: the gripper itself."""
    import cv2

    from robot_pick.arm.driver import RealArm
    from robot_pick.perception.camera import StereoCamera
    from robot_pick.perception.hand_eye import load_T_tool_cam
    from robot_pick.perception.objects import SELF_MASK_FILE, build_self_mask, save_self_mask
    from robot_pick.perception.stereo_depth import StereoDepth

    arm = RealArm(cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), cfg["arm_api"]["arm_id"])
    T_tc = load_T_tool_cam()
    sd = StereoDepth(cfg)
    cam = StereoCamera.from_config(cfg)
    s = arm.state()
    print(f"gripper opening {s.gripper:.2f} (keep it like this when observing; the jaws' image moves with it)")
    input("Clear the table under the gripper (flat paper is fine), then Enter: ")
    frames = []
    try:
        for i in range(args.frames):
            for _ in range(3):
                cam.read()
            a, b, _ = cam.read()
            L, depth, K = sd.compute(a, b)
            frames.append((depth, arm.state().tcp @ T_tc))
            print(f"  frame {i + 1}/{args.frames}")
    finally:
        cam.close()
    mask = build_self_mask(frames, K)
    save_self_mask(mask, s.gripper)
    view = L.copy()
    view[mask] = (0.4 * view[mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    out = ROOT / "data" / "self_mask_view.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), view)
    print(f"masked {100 * mask.mean():.0f} % of the image; saved {SELF_MASK_FILE}; red overlay: {out}")
    return 0


def cmd_objects(cfg: dict, args) -> int:
    from robot_pick.memory.db import ObjectDB, describe

    db = ObjectDB()
    if args.clear:
        db.clear()
        print("object DB cleared")
        return 0
    rows = db.find(args.query, include_gone=args.all) if args.query else db.list(include_gone=args.all)
    for o in rows:
        print(describe(o))
    if not rows:
        print("no objects" + (f" matching {args.query!r}" if args.query else ""))
    return 0


def cmd_touch(cfg: dict, args) -> int:
    from robot_pick.memory.db import ObjectDB, describe

    db = ObjectDB()
    o = db.get(int(args.target)) if args.target.isdigit() else next(iter(db.find(args.target)), None)
    if o is None:
        print(f"no object {args.target!r} in the DB (run observe first)")
        return 1
    print("target:", describe(o))
    if o["status"] != "present":
        print(f"  note: it is {o['status']}, last seen {time.time() - o['last_seen']:.0f} s ago")
    safe = _safe(cfg, args.real)
    clearance = cfg["touch"]["clearance_m"] if args.clearance is None else args.clearance / 100
    r = hover_over(cfg, safe, np.array([o["x"], o["y"], o["top_z"]]), clearance)
    print({k: v for k, v in r.items() if k != "check"})
    return 0 if r.get("ok") else 1


def _nearest(r: dict, query: str | None, xy: np.ndarray, radius: float):
    """The located observation matching the query nearest to xy (within radius), with its id."""
    from robot_pick.perception.detect import split_query

    colours, noun = split_query(query or "")
    best, best_d = (None, None), radius
    for i, o in r["objects"]:
        if o is None:
            continue
        if noun and noun not in o.label and not (colours and o.colour in colours):
            continue
        d = float(np.hypot(*(o.centroid[:2] - xy)))
        if d < best_d:
            best, best_d = (i, o), d
    return best


# -- whole-chain check before anything moves (operator 2026-12-06: "the motion planner needs to become much better")

def _pose(x: float, y: float, z: float, yaw: float):
    """The pick's tool pose: gripper-down (robot_pick.arm.driver.down), or, for this pick's PICK_CONTEXT["tilt"]
    (deg), the approach axis leaned outward (away from the base) by that much: the arm reaches further than
    straight down allows (operator 2026-12-06: "it just won't be a vertical pick up")."""
    from robot_pick.arm.driver import down

    T = down(x, y, z, yaw)
    t = math.radians(PICK_CONTEXT.get("tilt", 0.0) or 0.0)
    if not t:
        return T
    r = np.array([x, y, 0.0])
    r = r / (np.linalg.norm(r) or 1.0)
    k = np.cross([0.0, 0.0, 1.0], r)  # horizontal, across the radial direction
    for sgn in (1.0, -1.0):
        a = sgn * t
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
        T2 = T.copy()
        T2[:3, :3] = R @ T[:3, :3]
        if float(T2[:3, 1] @ r) > 0:  # the approach (tool +y) leans outward
            return T2
    return T


_SIM: dict = {}
PICK_CONTEXT: dict = {"others": [], "container": None}  # set by cmd_pick: the scene's other objects, the container


def _sim(cfg: dict):
    """An in-process twin SafeArm (same IK, limits, table and self-collision checks as the real one)."""
    if "safe" not in _SIM:
        _SIM["safe"] = _safe(cfg, False)
        tc = _SIM["safe"].tool_clearance
        _SIM["pts"] = {k: V[:: max(1, len(V) // 300)] for k, V in (tc.verts.items() if tc else [])}
        _SIM["cam"] = tc.camera if tc is not None else None
    return _SIM["safe"]


def _path(q0: np.ndarray, q1: np.ndarray, n: int = 10) -> list[np.ndarray]:
    """Joint samples of the move: the straight interpolation AND the executor's equal-speed path (every joint at
    the same rate, the small moves finish first)."""
    d = q1 - q0
    out = [q0 + d * t for t in np.linspace(0, 1, n)]
    m = float(np.abs(d[:7]).max())
    if m > 1e-6:
        for s in np.linspace(0, m, n):
            out.append(q0 + np.clip(d, -s, s))
    return out


def _points(sim, q8: np.ndarray) -> np.ndarray:
    poses = sim.model.fk_all(q8)
    parts = [V @ poses[k][:3, :3].T + poses[k][:3, 3] for k, V in _SIM["pts"].items() if k in poses]
    if _SIM["cam"] is not None and "tcp" in poses:
        parts.append(_SIM["cam"] @ poses["tcp"][:3, :3].T + poses["tcp"][:3, 3])
    return np.vstack(parts) if parts else np.zeros((0, 3))


def _keepouts(cfg: dict, target, phase: str) -> list[tuple]:
    """Obstacles as (kind, ...): ("box", cx, cy, yaw, half_len, half_wid, top, name) for every other object's
    footprint (oriented rectangle + margin, so a long object blocks only what it covers), and for the container
    ("wall", cx, cy, r_in, r_out, top, name) while the jaws are inside it. The target itself is never one."""
    m = cfg.get("into", {}).get("keepout_margin_m", 0.008)
    look = cfg["poses"].get("look")
    tip = None
    if isinstance(look, dict) and "safe" in _SIM:
        tip = _SIM["safe"].model.tcp(np.r_[np.radians(look["joints_deg"]), 0.5])[:2, 3]
    c = PICK_CONTEXT.get("container")
    out = []
    src = PICK_CONTEXT.get("container_src")
    if phase in ("approach", "hover") and target is not None:  # coming over the target: tilted jaws hang below the
        mt = cfg.get("plan", {}).get("target_margin_m", 0.015)   # tool point: the target is an obstacle until the descent
        if phase == "hover":  # hover is just above it by design: the jaws must only stay off the fruit itself
            mt = cfg.get("plan", {}).get("target_hover_margin_m", 0.005)
        out.append(("box", target.centroid[0], target.centroid[1], float(getattr(target, "yaw", 0.0) or 0.0),
                    target.size[0] / 2 + mt, target.size[1] / 2 + mt, target.top_z + mt, f"target {target.label}"))
    for o in PICK_CONTEXT.get("others", []):
        if o is target or o is src or (o is c and phase == "inside"):
            continue  # (the container's raw measurement is replaced by `c`: known size, fitted centre)
        if tip is not None and o.top_z > 0.04 and np.linalg.norm(o.centroid[:2] - tip) < 0.045:
            continue  # the gripper's own jaws, seen from the look pose (they hang into the view)
        if o.top_z > 0.03 and o.cameras != "LR" and 0 < o.n_points < 500:
            continue  # a tall, thin, one-camera phantom (parts of the arm in view): real tall things are 1000s of points
        if o.top_z > 0.04 and min(o.size[0], o.size[1]) < 0.015:
            continue  # tall but under 1.5 cm thick: the gripper's own jaw plates at the edge of the view (9.4 x 0.6 x 8.4 cm)
        if target is not None and np.linalg.norm(o.centroid[:2] - target.centroid[:2]) < (
                cfg["grasp"].get("max_refine_shift_m", 0.04) if o.label == target.label else 0.025):
            continue  # the target itself, seen again (the close look can move its estimate by up to 4 cm)
        out.append(("box", o.centroid[0], o.centroid[1], float(getattr(o, "yaw", 0.0) or 0.0),
                    o.size[0] / 2 + m, o.size[1] / 2 + m, o.top_z + m, o.label))
    if c is not None and phase == "inside":
        R = min(c.size[0], c.size[1]) / 2
        out.append(("wall", c.centroid[0], c.centroid[1], R - 0.008, R + m, c.top_z + m, "container rim"))
    elif c is not None and not any(o is c for o in PICK_CONTEXT.get("others", [])):
        mc = cfg.get("into", {}).get("container_margin_m", m)
        out.append(("box", c.centroid[0], c.centroid[1], float(getattr(c, "yaw", 0.0) or 0.0),
                    c.size[0] / 2 + mc, c.size[1] / 2 + mc, c.top_z + mc, "container"))
    return out


def _hits(sim, qs: list[np.ndarray], keep: list[tuple]) -> str:
    for q in qs:
        P = _points(sim, q)
        for k in keep:
            if k[0] == "box":
                _, cx, cy, yaw, hl, hw, top, name = k
                dx, dy = P[:, 0] - cx, P[:, 1] - cy
                a, b = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy
                hit = (np.abs(a) < hl) & (np.abs(b) < hw) & (P[:, 2] < top)
            else:
                _, cx, cy, r_in, r_out, top, name = k
                rr = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
                hit = (rr < r_out) & (rr >= r_in) & (P[:, 2] < top)
            if np.any(hit):
                return f"the gripper would touch the {name} at ({cx * 100:.1f}, {cy * 100:.1f}) cm"
    return ""


def check_chain(cfg: dict, safe, x: float, y: float, top: float, yaw: float, z_travel: float, target=None) -> str:
    """Dry-run the whole pick from the real arm's joints in the twin: above -> hover -> grasp -> lift
    [-> carry over the container -> lower in -> up] -> look. '' when every move passes SafeArm (limits, table,
    self-collision) and keeps the gripper out of the other objects and the container; else the first problem."""
    import contextlib
    import io

    from robot_pick.arm.driver import down

    g, into = cfg["grasp"], cfg.get("into", {})
    sim = _sim(cfg)
    sim.arm.q = np.asarray(safe.arm.state().q, float).copy()
    dz = PICK_CONTEXT.get("tilt_dz", 0.0) or 0.0
    z_hover = max(top + g["hover_m"], g.get("min_hover_z_m", 0.0)) + dz
    z_grasp = max(g["min_tip_z_m"], top - g["depth_m"]) + dz
    moves = [("above it", _pose(x, y, max(z_travel, top + 0.03), yaw), "approach"),
             ("hover", _pose(x, y, z_hover, yaw), "hover"),
             ("grasp", _pose(x, y, z_grasp, yaw), "out"),
             ("lift", _pose(x, y, z_travel, yaw), "out")]
    c = PICK_CONTEXT.get("container")
    if c is not None and into.get("allow_tall_drop") and _too_tall(cfg, c):
        c = None  # released over the rim by release_over_rim, which checks its own moves before it runs
    if c is not None:
        zc = into.get("max_tool_z_m", 0.075)
        zr = max(g["min_tip_z_m"], z_grasp + into.get("floor_m", 0.005) + into.get("release_gap_m", 0.005))
        moves += [("up to carry height", _pose(x, y, zc, yaw), "out"),
                  ("over the container", _pose(c.centroid[0], c.centroid[1], zc, yaw), "out"),
                  ("lower it in", _pose(c.centroid[0], c.centroid[1], zr, yaw), "inside"),
                  ("up", _pose(c.centroid[0], c.centroid[1], zc, yaw), "inside")]
    q_up = np.radians(cfg["poses"]["look"]["joints_deg"])  # first: up and turn toward it at the folded look height
    q_up[0] = math.atan2(y, x)
    q_up[6] = sim.arm.q[6]
    if np.degrees(np.abs(q_up - sim.arm.q[:7])).max() > 3.0:
        q0 = sim.arm.q.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            r = sim.move_to_joints(q_up, label="up and turn toward it")
        if not r.get("ok"):
            return f"up and turn toward it: {'; '.join(r.get('problems', [])) or r.get('status')}"
        if hit := _hits(sim, _path(q0, sim.arm.q.copy()), _keepouts(cfg, target, "out")):
            return f"up and turn toward it: {hit}"
    for label, T, phase in moves:
        q0 = sim.arm.q.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            r = sim.move_to(T, label=label)
        if not r.get("ok"):
            return f"{label}: {'; '.join(r.get('problems', [])) or r.get('status')}"
        if hit := _hits(sim, _path(q0, sim.arm.q.copy()), _keepouts(cfg, target, phase)):
            return f"{label}: {hit}"
    q0 = sim.arm.q.copy()
    with contextlib.redirect_stdout(io.StringIO()):
        r = go_view(cfg, sim)
    if not r.get("ok"):
        return f"back to look: {'; '.join(r.get('problems', [])) or r.get('status')}"
    if hit := _hits(sim, _path(q0, sim.arm.q.copy()), _keepouts(cfg, target, "out")):
        return f"back to look: {hit}"
    vd.chain(cfg, sim, target, lambda: _keepouts(cfg, target, "out"))  # the checked path + keep-outs, drawn
    return ""


def choose_approach(cfg: dict, safe, x: float, y: float, top: float, yaw: float, target=None) -> tuple:
    """Search travel height and jaw turn (yaw / yaw + 180 deg: the jaws are symmetric) for a pick that passes
    check_chain end to end. Returns (z_travel, yaw, '') or (None, None, the problems)."""
    tried = []
    PICK_CONTEXT["tilt"], PICK_CONTEXT["tilt_dz"] = 0.0, 0.0  # gripper-down first
    base = [yaw]
    if target is not None:  # round (or tiny) objects can be gripped either way: the jaws may turn 90 deg
        a_, b_ = sorted(target.size[:2])
        if b_ < 1.35 * a_ or b_ < 0.02:
            base.append(yaw + math.pi / 2)
    mid = _yaw(cfg)  # the jaw turn with joint 7 near the middle of its range
    yaws = []
    for y0 in base:  # each direction as the equivalent (mod 180 deg, the jaws are symmetric) nearest the middle
        yaws.append(min((y0 + k * math.pi for k in range(-3, 4)), key=lambda v: abs(v - mid)))
    for y0 in list(yaws):
        yaws += [y0 + math.pi, y0 - math.pi]
    for z_t in cfg.get("plan", {}).get("travel_heights_m", [0.075, 0.065, 0.055]):
        if z_t < top + 0.025:
            continue
        for yw in yaws:
            bad = check_chain(cfg, safe, x, y, top, yw, z_t, target)
            if not bad:
                return z_t, yw, ""
            tried.append(f"travel {z_t * 100:.1f} cm, jaws {math.degrees(yw):.0f} deg: {bad}")
    for tilt in cfg.get("plan", {}).get("tilts_deg", [15, 25, 35]):  # out of gripper-down reach: lean outward
        PICK_CONTEXT["tilt"] = float(tilt)
        for yw in yaws:
            dz = _tilt_dz(cfg, safe, x, y, max(cfg["grasp"]["min_tip_z_m"], top - cfg["grasp"]["depth_m"]), yw)
            if dz is None:
                tried.append(f"tilt {tilt} deg, jaws {math.degrees(yw):.0f} deg: unreachable")
                continue
            PICK_CONTEXT["tilt_dz"] = dz
            for z_t in cfg.get("plan", {}).get("travel_heights_m", [0.075, 0.065, 0.055]):
                bad = check_chain(cfg, safe, x, y, top, yw, z_t, target)
                if not bad:
                    print(f"  plan: no gripper-down pick reaches it: tilted {tilt:.0f} deg outward, grasp raised "
                          f"{dz * 1000:.0f} mm so the lowest jaw point stays {cfg.get('plan', {}).get('tilt_jaw_floor_m', 0.015) * 100:.1f} cm up")
                    return z_t, yw, ""
                tried.append(f"tilt {tilt} deg, travel {z_t * 100:.1f} cm, jaws {math.degrees(yw):.0f} deg: {bad}")
    PICK_CONTEXT["tilt"], PICK_CONTEXT["tilt_dz"] = 0.0, 0.0
    return None, None, " | ".join(tried)


def _tilt_dz(cfg: dict, safe, x: float, y: float, z_grasp: float, yaw: float):
    """How much higher a tilted grasp must be so the lowest point of either jaw (meshes, in the twin) stays
    plan.tilt_jaw_floor_m above the table. None if the tilted grasp pose is unreachable."""
    import contextlib
    import io

    sim = _sim(cfg)
    sim.arm.q = np.asarray(safe.arm.state().q, float).copy()
    with contextlib.redirect_stdout(io.StringIO()):
        r = sim.move_to(_pose(x, y, z_grasp, yaw), label="tilted grasp")
    if not r.get("ok") and "outside" not in str(r.get("problems", "")):
        return None
    tc = sim.tool_clearance
    if tc is None:
        return 0.0
    h = tc.heights(np.asarray(sim.arm.q, float))
    low = min((v for k, v in h.items() if "Jaw" in k), default=z_grasp)
    return max(0.0, cfg.get("plan", {}).get("tilt_jaw_floor_m", 0.015) - low)


def find_and_refine(cfg: dict, safe, scene: "Scene", query: str, *, yaw_for=None, real: bool, first=None) -> dict:
    """Observe from where the arm is; pick the best match; move above it (at the view height, jaws at
    yaw_for(obs) or the view yaw); observe again from there and keep the close estimate.
    Returns {ok, first, close, shift_m, yaw, reason}."""
    from robot_pick.arm.driver import down

    prompts = _prompts(cfg, [query])
    if first is not None:  # already observed (with the container, by the swipe, or by the last check): reuse it
        r1 = first
    else:
        r1 = scene.observe(prompts)
    if "footprint" in r1:
        print_observation(r1)
    oid, o1 = _pick(r1, query)
    if o1 is None and any(n in query.lower() for n in _MAX_SIZE):  # a small fruit: look again from lower down
        from robot_pick.arm.driver import down as _down

        vx, vy, vz, vyaw = cfg["poses"]["view"]
        m = safe.move_to(_down(vx, vy, vz, vyaw), label="closer look for a small object")
        if m.get("ok"):
            r1 = scene.observe(prompts)
            print_observation(r1)
            oid, o1 = _pick(r1, query)
    if o1 is None:
        return {"ok": False, "reason": f"no {query!r} located (see the live view)"}
    print(f"first sighting #{oid}: {o1.describe()}")
    PICK_CONTEXT["others"] = _drop_container_ghosts([o for _, o in r1["objects"] if o is not None],
                                                    PICK_CONTEXT.get("container"), PICK_CONTEXT.get("into_name"))
    yaw = yaw_for(o1) if yaw_for else _yaw(cfg)
    z_t, yw, why = choose_approach(cfg, safe, float(o1.centroid[0]), float(o1.centroid[1]), o1.top_z, yaw, o1)
    if z_t is None:
        return {"ok": False, "first": o1, "reason": f"no safe way to pick it from here: {why}"}
    v = cfg["poses"]["view"]
    cfg["poses"]["view"] = [v[0], v[1], z_t, v[3]]  # this pick's travel height
    PICK_CONTEXT["approach"] = (float(o1.centroid[0]), float(o1.centroid[1]), float(yw), z_t)
    print(f"  plan: whole pick checked in the twin: travel {z_t * 100:.1f} cm, jaws {math.degrees(yw):.0f} deg")
    yaw = yw
    return approach_and_refine(cfg, safe, scene, query, o1, yaw=yaw, real=real)


def approach_and_refine(cfg: dict, safe, scene: "Scene", query: str, o1, *, yaw: float, real: bool) -> dict:
    """Move straight above the estimate o1 (view height, jaws at yaw) and observe again from there: closer,
    and in nearly the pose the grasp starts from. Returns {ok, first, close, shift_m, yaw, reason}."""
    from robot_pick.arm.driver import down
    from robot_pick.planning.grasp import combine_looks, plan_grasp

    prompts = _prompts(cfg, [query])
    z_view = cfg["poses"]["view"][2]
    sk = cfg["grasp"].get("refine_skip") or {}
    skip = bool(real and sk and o1.score >= sk.get("min_score", 1.1) and o1.n_points >= sk.get("min_points", 10**9)
                and o1.cameras == "LR" and max(o1.size[0], o1.size[1]) >= sk.get("min_size_m", 1.0))
    skip = skip or bool(real and not cfg["grasp"].get("refine", True))  # no close look this time: open on the way
    grip = None
    if skip:  # no close look: open the jaws on the way (the self mask only matters for a look)
        grip = plan_grasp(o1, yaw, cfg["grasp"]).open_frac
        if safe.arm.state().gripper >= grip - 0.04:
            grip = None  # already open: a gripper goal a few steps beyond where the jaws rest reads as 'stalled'
    from robot_pick.app import blend

    wps = []
    if real:  # first up and turn toward it at the folded look height (raise before rotating: a descending turn tipped the cup)
        q_up = np.radians(cfg["poses"]["look"]["joints_deg"])
        q_up[0] = math.atan2(o1.centroid[1], o1.centroid[0])
        q_now_ = np.asarray(safe.arm.state().q[:7], float)
        q_up[6] = q_now_[6]
        if np.degrees(np.abs(q_up - q_now_)).max() > 3.0:
            wps.append(lambda a: a.move_to_joints(q_up, label="up and turn toward it"))
    m = blend.run(cfg, safe, "above it", wps + [  # config motion.blend: one motion (incl. a wrist pre-turn), no settle
        lambda a: a.move_to(_pose(o1.centroid[0], o1.centroid[1], max(z_view, o1.top_z + 0.03), yaw), gripper=grip,
                            label="above it" + (", jaws opening on the way" if grip else ", to look again"))])
    if not m.get("ok"):
        return {"ok": False, "first": o1, "reason": f"could not move above it: {m.get('status')}"}
    if not (real and cfg["grasp"].get("refine", True)):
        return {"ok": True, "first": o1, "close": o1, "shift_m": 0.0, "yaw": yaw}
    sk = cfg["grasp"].get("refine_skip") or {}
    if (sk and o1.score >= sk.get("min_score", 1.1) and o1.n_points >= sk.get("min_points", 10**9)
            and o1.cameras == "LR" and max(o1.size[0], o1.size[1]) >= sk.get("min_size_m", 1.0)):
        print(f"  first sighting is solid (score {o1.score:.2f}, {o1.n_points} points, both cameras): no second look")
        return {"ok": True, "first": o1, "close": o1, "shift_m": 0.0, "yaw": yaw, "note": "first sighting kept"}
    r2 = scene.observe(prompts)
    print_observation(r2)
    _, o2 = _nearest(r2, query, o1.centroid[:2], cfg["grasp"]["max_refine_shift_m"])
    if o2 is not None:
        print(f"close look: {o2.describe()}")
    o, note = combine_looks(o1, o2)
    shift = float(np.hypot(*(o.centroid[:2] - o1.centroid[:2]))) if o is not o1 else (0.0 if o2 is not None else math.nan)
    print(f"  {note}; moved the estimate {shift * 100:.1f} cm" if shift == shift else f"  {note}")
    return {"ok": True, "first": o1, "close": o, "shift_m": shift, "yaw": yaw, "note": note}


def cmd_touch_test(cfg: dict, args) -> int:
    """P3 acceptance, measured at run time. Per trial: view pose -> you place the object -> observe ->
    above it -> observe again close up -> hover 2 cm above the close estimate -> observe from the hover
    pose (where the camera now sees the object, relative to the jaws) -> lift. Pass: every trial's
    estimated horizontal error <= 2 cm. --measure also asks for a hand measurement."""
    from robot_pick.arm.driver import down

    if not args.real:
        print("the touch test moves the real arm: add --real")
        return 1
    safe = _safe(cfg, True)
    scene = Scene(cfg, backend=args.backend, rerun=args.rerun)
    TOUCH_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not TOUCH_CSV.exists()
    rows = []
    clearance = cfg["touch"]["clearance_m"]
    try:
        with open(TOUCH_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["time", "backend", "query", "trial", "label", "first_x_cm", "first_y_cm", "close_x_cm",
                            "close_y_cm", "top_cm", "view_shift_cm", "reached_x_cm", "reached_y_cm", "reached_z_cm",
                            "arm_miss_cm", "hover_seen_offset_cm", "estimated_error_cm", "measured_horizontal_cm",
                            "measured_gap_cm"])
            for trial in range(1, args.n + 1):
                print(f"\n=== trial {trial}/{args.n} ===")
                if not go_view(cfg, safe).get("ok"):
                    print("could not reach the view pose; stopping")
                    break
                lo, hi = cfg["touch"]["reach_r_m"]
                print(f"put it {lo * 100:.0f}-{hi * 100:.0f} cm from the base's rotation axis, in front "
                      f"(between the light blue arcs in the live view http://localhost:{LIVE_PORT})")
                if input(f"Place the {args.prompt} at a new spot, hands clear, then Enter (q quits): ").strip() == "q":
                    break
                fr = find_and_refine(cfg, safe, scene, args.prompt, real=True)
                if not fr["ok"]:
                    print(f"trial skipped: {fr['reason']}")
                    continue
                o = fr["close"]
                target = np.array([o.centroid[0], o.centroid[1], o.top_z + clearance])
                h = safe.move_to(down(*target, fr["yaw"]), label=f"hover {clearance * 100:.0f} cm above it")
                if not h.get("ok"):
                    print(f"hover not reached ({h.get('status')}); trial skipped")
                    lift(cfg, safe)
                    continue
                time.sleep(0.5)
                reached = safe.arm.state().tcp[:3, 3]
                arm_miss = float(np.hypot(*(reached[:2] - target[:2])))
                # from the hover pose: where is the object relative to the jaws now?
                r3 = scene.observe(_prompts(cfg, [args.prompt]))
                _, o3 = _nearest(r3, args.prompt, o.centroid[:2], 0.04)
                seen = float(np.hypot(*(o3.centroid[:2] - reached[:2]))) if o3 is not None else math.nan
                est = seen if o3 is not None else float(np.hypot(*(o.centroid[:2] - reached[:2])))
                print(f"tool reached ({reached[0] * 100:.1f}, {reached[1] * 100:.1f}, {reached[2] * 100:.1f}) cm, "
                      f"target ({target[0] * 100:.1f}, {target[1] * 100:.1f}, {target[2] * 100:.1f}): arm missed by "
                      f"{arm_miss * 100:.1f} cm")
                print(f"  first vs close-up estimate: {fr['shift_m'] * 100:.1f} cm apart")
                print("  seen from the hover pose: object centre " + (f"{seen * 100:.1f} cm from the jaw centre"
                                                                       if o3 is not None else "not visible (under the jaws)"))
                print(f"  => estimated horizontal error {est * 100:.1f} cm ({'ok' if est <= 0.02 else 'TOO BIG'})")
                dxy = gap = ""
                if args.measure:
                    print("Measure from the point midway between the jaw tips:")
                    dxy = _ask_float("  horizontal distance to the object's centre, cm (Enter = skip): ")
                    gap = _ask_float("  vertical gap down to the object's top, cm (Enter = skip): ")
                c = lambda v: round(v * 100, 1)
                row = [time.strftime("%Y-%m-%d %H:%M:%S"), scene.cfg["detect"]["backend"], args.prompt, trial, o.label,
                       c(fr["first"].centroid[0]), c(fr["first"].centroid[1]), c(o.centroid[0]), c(o.centroid[1]),
                       c(o.top_z), c(fr["shift_m"]), *(c(v) for v in reached), c(arm_miss), c(seen), c(est), dxy, gap]
                w.writerow(row)
                f.flush()
                rows.append(row)
                lift(cfg, safe)
    finally:
        scene.close()
    return _touch_summary(rows)


def _ask_float(prompt: str):
    while True:
        s = input(prompt).strip().lower().replace(",", ".").removesuffix("cm").strip()
        if not s:
            return ""
        try:
            return float(s)
        except ValueError:
            print("  a number in cm, e.g. 0.8")


def _touch_summary(rows: list) -> int:
    print(f"\n=== touch test: {len(rows)} trials (saved to {TOUCH_CSV}) ===")
    for r in rows:
        extra = f", measured by hand {r[17]} cm" if r[17] != "" else ""
        print(f"  trial {r[3]}: object at ({r[7]}, {r[8]}) cm, top {r[9]} cm -> estimated error {r[16]} cm "
              f"(views {r[10]} cm apart, arm missed {r[14]} cm){extra}")
    if not rows:
        print("no trials completed: not judged")
        return 1
    est = [r[16] for r in rows]
    meas = [r[17] for r in rows if r[17] != ""]
    ok = len(rows) >= 5 and max(est) <= 2.0 and (not meas or max(meas) <= 2.0)
    print(f"estimated error: mean {np.mean(est):.1f} cm, max {max(est):.1f} cm"
          + (f"; by hand: mean {np.mean(meas):.1f}, max {max(meas):.1f} cm" if meas else "")
          + f" -> {'PASS' if ok else 'NOT PASSED'} (need 5 trials, each <= 2 cm)")
    return 0 if ok else 1


def grasp_and_lift(cfg: dict, safe, o, look_yaw: float, *, query: str, real: bool, backend: str,
                   shift_m: float = math.nan) -> dict:
    """From an object estimate (best: the close look from above it): plan the grasp, turn the jaws, open,
    hover, descend, close, check, lift, check again. Logs to data/picks.csv.
    Returns {ok, picked, plan, closed_mm, after_lift_mm, stopped_at, reason}."""
    from robot_pick.arm.driver import down
    from robot_pick.planning.grasp import holding, plan_grasp

    g = cfg["grasp"]
    for name, h in (g.get("known_height_m") or {}).items():  # stereo depth under-reads small dark fruit (0.2-0.6 cm
        if name in (query or "").lower() and o.top_z < h:  # for a ~1.2 cm blueberry): use the known height
            import copy

            o = copy.copy(o)
            o.top_z = float(h)
            print(f"  {name}: depth read the top low; using the known height {h * 100:.1f} cm")
    for name, z in (g.get("min_tip_z_by_object") or {}).items():  # small fruit: tips a little lower
        if name in (query or "").lower():
            g = {**g, "min_tip_z_m": float(z)}
    plan = plan_grasp(o, look_yaw, g)
    if not plan.ok and "wider than the jaws" in (plan.reason or ""):  # across the other axis (the narrow side)
        import copy as _cp

        o90 = _cp.copy(o)
        o90.yaw = float(getattr(o, "yaw", 0.0) or 0.0) + math.pi / 2
        o90.size = (o.size[1], o.size[0], o.size[2])
        p90 = plan_grasp(o90, look_yaw + math.pi / 2, g)
        if p90.ok:
            print(f"  too wide that way ({plan.reason}): closing across the other side instead")
            plan, o = p90, o90
    print(plan.describe())
    out = {"ok": False, "picked": False, "plan": plan, "closed_mm": None, "after_lift_mm": None,
           "stopped_at": None, "reason": ""}
    if not plan.ok:
        return {**out, "stopped_at": "plan", "reason": plan.reason}
    ap = PICK_CONTEXT.get("approach")
    same = ap is not None and math.hypot(plan.x - ap[0], plan.y - ap[1]) < 0.003 and \
        abs(math.remainder(plan.yaw - ap[2], 2 * math.pi)) < math.radians(2)
    if same:  # nothing moved since the whole pick was checked: no second search (it costs 1-3 s)
        print("  plan: unchanged since the twin check")
    if real and not same:  # the close look moved/turned the grasp: search the rest of the pick again
        import dataclasses

        z_t, yw, why = choose_approach(cfg, safe, plan.x, plan.y, o.top_z, plan.yaw, o)
        if z_t is None:
            print("pick stopped: no safe way after the close look: " + why)
            return {**out, "stopped_at": "plan", "reason": "no safe way after the close look: " + why}
        v = cfg["poses"]["view"]
        if z_t != v[2]:
            cfg["poses"]["view"] = [v[0], v[1], z_t, v[3]]
            print(f"  plan: travel height now {z_t * 100:.1f} cm")
        if abs(yw - plan.yaw) > 1e-6:
            plan = dataclasses.replace(plan, yaw=yw)
            out["plan"] = plan  # the set-down after the pick must use the jaw turn that was executed
            print(f"  plan: jaws turned {math.degrees(yw):.0f} deg: that one passes")
    if PICK_CONTEXT.get("tilt_dz"):  # a tilted grasp: raised so the lowest jaw point stays off the table
        import dataclasses as _dc

        plan = _dc.replace(plan, z_grasp=plan.z_grasp + PICK_CONTEXT["tilt_dz"], z_hover=plan.z_hover + PICK_CONTEXT["tilt_dz"])
        out["plan"] = plan
        print(f"  tilted {PICK_CONTEXT['tilt']:.0f} deg: close at {plan.z_grasp * 100:.1f} cm, hover {plan.z_hover * 100:.1f} cm")
    vd.grasp(plan, o, g["max_open_mm"])  # the chosen grasp, drawn
    need_open = safe.arm.state().gripper < plan.open_frac - 0.03  # open at travel height, well above the fruit
    from robot_pick.app import blend

    turn = abs(math.remainder(plan.yaw - look_yaw, math.pi)) > math.radians(10)
    open_on_turn = plan.open_frac if need_open else None  # blended: the jaws open during the turn, at travel height
    if turn and blend.enabled(cfg):
        need_open = False
    if turn and not blend.enabled(cfg):
        r = safe.move_to(_pose(plan.x, plan.y, cfg["poses"]["view"][2], plan.yaw),
                         gripper=plan.open_frac if need_open else None, label="turn the jaws (and open them)")
        if not r.get("ok"):
            return {**out, "stopped_at": "turn the jaws", "reason": f"{r.get('status')} {r.get('problems', '')}".strip()}
        need_open = False
    if need_open:
        r = safe.gripper(plan.open_frac)
        if not r.get("ok"):
            return {**out, "stopped_at": "open", "reason": f"{r.get('status')} {r.get('problems', '')}".strip()}
    last = cfg["grasp"].get("final_descent_m", 0.01)  # the last cm: a short, slow, straight move (jaws vertical)
    steps = [
        ("hover", lambda: _slow(safe, lambda: safe.move_to(_pose(plan.x, plan.y, plan.z_hover, plan.yaw), label="pre-grasp, above it"))),
        ("descend", lambda: _slow(safe, lambda: safe.move_to(_pose(plan.x, plan.y, plan.z_grasp + last, plan.yaw),
                                                             label=f"down to {last * 100:.0f} cm above grasp height"))),
    ] if not blend.enabled(cfg) else [  # blended (config motion.blend): (turn the jaws ->) hover -> 1 cm above, one motion
        ("hover", lambda: blend.run(cfg, safe, "hover, down to 1 cm above", (
            [lambda a: a.move_to(_pose(plan.x, plan.y, cfg["poses"]["view"][2], plan.yaw), gripper=open_on_turn,
                                 label="turn the jaws (and open them)")] if turn else []) + [
            (lambda a: a.move_to(_pose(plan.x, plan.y, plan.z_hover, plan.yaw), label="pre-grasp, above it"), _SPEEDS["descent"]),
            (lambda a: a.move_to(_pose(plan.x, plan.y, plan.z_grasp + last, plan.yaw),
                                 label=f"down to {last * 100:.0f} cm above grasp height"), _SPEEDS["descent"])])),
    ]
    steps += [
        ("last cm", lambda: _slow(safe, lambda: safe.move_to(_pose(plan.x, plan.y, plan.z_grasp, plan.yaw), label="the last cm, slowly"),
                                  cfg["grasp"].get("final_descent_speed_fraction", 0.1))),
        ("close", lambda: close_with_force(safe, g, query, plan.width_m)),
    ]
    for name, step in steps:
        vd.status(name)
        r = step()
        if not r.get("ok"):
            print(f"pick stopped at '{name}': {r.get('status')} {r.get('problems', '')}")
            voice.event("stopped", item=query, reason=f"{r.get('status')} {r.get('problems', '')}")
            vd.status(result=f"{query}: stopped at '{name}': {r.get('status')}")
            if name in ("hover", "descend", "last cm", "close"):
                lift(cfg, safe, plan.yaw)
            return {**out, "stopped_at": name, "reason": f"{r.get('status')} {r.get('problems', '')}".strip()}
    time.sleep(0.0 if blend.enabled(cfg) else 0.15)  # the gripper call returned once the jaws stood still
    held, mm = holding(safe.arm.state().gripper, g)
    if PICK_CONTEXT.pop("closed_on_floor", False):  # reached the floor gap: maybe empty, maybe a berry its size
        held = True  # carry on and release over the container: if it was empty, the round's check retries the berry
        print("  jaws reached their floor gap: uncertain whether the berry is held; carrying on (the check will tell)")
    print(f"jaws closed at {mm:.0f} mm apart: {'something is between them' if held else 'closed on nothing (missed)'}")
    vd.status("lift")
    # the first 1.2 cm straight up, slowly, as its own short move (a long equal-speed lift curves sideways at the start and
    # rolled a loosely held strawberry over the table, 2026-12-06), then the rest of the way up
    first = g.get("first_lift_m", 0.012)
    _slow(safe, lambda: safe.move_to(_pose(plan.x, plan.y, plan.z_grasp + first, plan.yaw), label="the first cm up, slowly"),
          g.get("final_descent_speed_fraction", 0.1))
    blend.run(cfg, safe, "lift", [lambda a: a.move_to(_pose(plan.x, plan.y, cfg["poses"]["view"][2], plan.yaw), label="lift")])
    time.sleep(0.0 if blend.enabled(cfg) else 0.15)
    still, mm2 = holding(safe.arm.state().gripper, g)
    ok = held and still
    print(f"after lifting: jaws {mm2:.0f} mm apart -> {'PICKED' if ok else 'NOT PICKED'}")
    voice.event("picked" if ok else "missed", item=query, dropped=held and not still)
    PICK_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not PICK_CSV.exists()
    with open(PICK_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["time", "real", "backend", "query", "x_cm", "y_cm", "top_cm", "yaw_deg", "width_cm",
                        "view_shift_cm", "closed_mm", "after_lift_mm", "picked"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), real, backend, query,
                    round(plan.x * 100, 1), round(plan.y * 100, 1), round(o.top_z * 100, 1),
                    round(math.degrees(plan.yaw)), round(plan.width_m * 100, 1),
                    round(shift_m * 100, 1), round(mm), round(mm2), ok])
    reason = "" if ok else ("closed on nothing" if not held else "dropped it while lifting")
    vd.status(result=f"{query}: " + (f"PICKED, jaws {mm2:.0f} mm apart" if ok else f"NOT PICKED ({reason})"))
    return {**out, "ok": True, "picked": ok, "closed_mm": mm, "after_lift_mm": mm2, "reason": reason}


def _drop_container_ghosts(objects: list, container, into: str | None) -> list:
    """Earlier sightings of the container (it moved; or a tall box mislabelled 'cube') away from where it is now:
    they are not obstacles and not cups (operator 2026-12-06: 4 ghost cups in the model)."""
    if container is None:
        return objects
    R = max(container.size[0], container.size[1]) / 2
    names = {"cup", "container", "cube", "mug", "glass", "box", (into or "cup").lower()}
    out = []
    for item in objects:
        o = item[1] if isinstance(item, tuple) else item
        if o is not None and o is not container and (o.top_z > 0.05 or str(o.label).lower() in names) and \
                np.linalg.norm(o.centroid[:2] - container.centroid[:2]) > R + 0.01 and o.top_z > 0.04:
            continue
        out.append(item)
    return out


def _left_out(r: dict, item: str, container) -> list:
    """The item's sightings that are NOT in the container (still on the table: not done)."""
    out = []
    for _, o in _pick(r, item, all_=True):
        if container is not None:
            R = max(container.size[0], container.size[1]) / 2 + 0.02  # in, on or against the container
            if np.linalg.norm(o.centroid[:2] - container.centroid[:2]) < R:
                continue  # in (or on) the container
        out.append(o)
    return out


def cmd_task(cfg: dict, args) -> int:
    """Put every listed object into the container in one session (models loaded once), without pausing between
    objects (operator 2026-12-06): one look at the start (the quick swipe with --scan, else a still look) maps
    everything; each object is then picked from that map straight after the last release (no look in between,
    no close look on a first attempt); one check at the end re-queues anything still outside the container
    (a miss, or one knocked out), whose retry uses the close look. Up to --tries attempts each."""
    import argparse as _ap

    safe = _safe(cfg, args.real)
    scene = Scene(cfg, backend=args.backend, rerun=args.rerun)
    vd.watch(safe)  # each executed move drawn as it runs
    vd.status(items=list(args.items), into=args.into, mode="REAL arm" if args.real else "SIMULATED (twin only)")
    _MAX_SIZE.update(cfg["detect"].get("max_size_m", {}) or {})
    _MIN_SIZE.update(cfg["detect"].get("min_size_m", {}) or {})
    _COLOURS.update(cfg["detect"].get("colour_of", {}) or {})
    _MAX_TOP.update(cfg["detect"].get("max_top_m", {}) or {})
    _ALIASES.update(cfg["detect"].get("aliases", {}) or {})
    tries = {it: 0 for it in args.items}
    prompts = _prompts(cfg, list(args.items) + ([args.into] if args.into else []))
    refine0 = cfg["grasp"].get("refine", True)
    t0 = time.time()

    def look_all(scan: bool) -> dict:
        vd.status("scan" if scan else "look")
        if not go_view(cfg, safe).get("ok"):
            raise RuntimeError("could not get to the look pose")
        if scene.self_mask is not None and abs(safe.arm.state().gripper - scene.mask_gripper) > 0.05:
            safe.gripper(scene.mask_gripper)
        if scan:
            from robot_pick.app.scan import scan_field

            voice.event("scanning")
            sw = scan_field(cfg, safe, scene, prompts)
            objs = [(so.db_id, so.obs) for so in sw.get("objects", [])]
            print(f"scan: {len(objs)} objects mapped")
            if objs:
                return {"objects": objs, "scan": True}
        r = scene.observe(prompts)
        print_observation(r)
        return r

    from robot_pick.perception.detect import split_query

    _TASK_ITEMS[:] = [split_query(it)[1] or it for it in args.items]
    voice.event("task_start", items=args.items, tries=args.tries)
    try:
        world = look_all(args.scan)
        rounds = 0
        container = container_src = None
        while True:
            rounds += 1
            todo = [it for it in args.items if tries[it] < args.tries and
                    (_left_out(world, it, PICK_CONTEXT.get("container")) or tries[it] == 0)]  # unseen: one try anyway
                                                                                              # (small fruit: closer look)
            if not todo:
                break
            print(f"\n--- round {rounds}: {', '.join(todo)} ---")
            for item in todo:
                tries[item] += 1
                print(f"\n=== {item} (attempt {tries[item]}/{args.tries}) ===")
                vd.status("plan", item=item, attempt=f"{tries[item]}/{args.tries}")
                # first attempt straight from the map for small round fruit; objects whose centre and orientation matter
                # (the strawberry: grabbed by its tip from a one-camera map estimate) always get the close look
                must_look = any(n in item.lower() for n in (cfg["grasp"].get("refine_first_attempt") or []))
                cfg["grasp"]["refine"] = refine0 and (tries[item] > 1 or must_look)
                ns = _ap.Namespace(query=item, into=args.into, scan=False, real=args.real, rerun=args.rerun,
                                   backend=args.backend, safe=safe, scene=scene, first=world, no_view=True,
                                   container=container, container_src=container_src)
                cmd_pick(cfg, ns)
                if PICK_CONTEXT.pop("container_unreachable", False):
                    c_ = PICK_CONTEXT.get("container")
                    where = f" at ({c_.centroid[0] * 100:.0f}, {c_.centroid[1] * 100:.0f}) cm" if c_ is not None else ""
                    raise RuntimeError(f"the {args.into}{where} cannot be reached for a release from any checked posture: "
                                       f"move it about 15-18 cm out on the left, then run again")
                if container is not None and PICK_CONTEXT.get("container") is not None and \
                        PICK_CONTEXT["container"] is not container:  # the check before a release found it moved
                    container = PICK_CONTEXT["container"]
                    print(f"  task: the {args.into} is now at ({container.centroid[0] * 100:.1f}, {container.centroid[1] * 100:.1f}) cm")
                if container is None and PICK_CONTEXT.get("container") is not None:  # the cup: found once, then fixed
                    container, container_src = PICK_CONTEXT["container"], PICK_CONTEXT.get("container_src")
                    print(f"  task: the {args.into} is at ({container.centroid[0] * 100:.1f}, {container.centroid[1] * 100:.1f}) cm for this run")
                if container is not None:
                    n0 = len(world["objects"])
                    world = {**world, "objects": _drop_container_ghosts(world["objects"], container, args.into)}
                    if len(world["objects"]) < n0:
                        print(f"  map: {n0 - len(world['objects'])} old {args.into} sighting(s) removed")
                        vd.forget_scan()
                ap = PICK_CONTEXT.get("approach")
                if ap is not None:  # whatever was there has been picked (or tried): off the map
                    world = {**world, "objects": [(i, o) for i, o in world["objects"] if o is None or
                                                  math.hypot(o.centroid[0] - ap[0], o.centroid[1] - ap[1]) > 0.025]}
            if not args.real:
                break
            world = look_all(False)  # the check: one look at the end of the round
            cont = PICK_CONTEXT.get("container")
            world = {**world, "objects": _drop_container_ghosts(world["objects"], cont, args.into)}
            left = {it: _left_out(world, it, cont) for it in args.items}
            seen = [f"{it} at ({o.centroid[0] * 100:.0f}, {o.centroid[1] * 100:.0f})" for it, os_ in left.items() for o in os_]
            print(f"check: still on the table: {', '.join(seen) or 'nothing'}")
            vd.status("check", left=[it for it, os_ in left.items() if os_], result=f"check: still on the table: {', '.join(seen) or 'nothing'}")
        cfg["grasp"]["refine"] = refine0
        print(f"\ntask finished in {time.time() - t0:.0f} s: " + ", ".join(f"{it} {tries[it]} attempt(s)" for it in args.items))
        vd.status("done", result=f"task finished in {time.time() - t0:.0f} s")
        voice.event("task_done", items=args.items, container=args.into, left=(lambda: [it for it in args.items if _left_out(world, it, PICK_CONTEXT.get("container"))]) if args.real else None)
        return 0
    except RuntimeError as e:
        print(f"task stopped: {e}")
        voice.event("task_stopped", reason=str(e), container=args.into)
        vd.status(result=f"task stopped: {e}")
        return 1
    finally:
        scene.close()


def cmd_pick(cfg: dict, args) -> int:
    """Find the object, look again from above, grasp it across its narrow side, lift, check the grip."""
    from robot_pick.planning.grasp import grasp_yaw

    _SPEEDS["descent"] = cfg["grasp"].get("descent_speed_fraction", 0.10)
    _MAX_SIZE.update(cfg["detect"].get("max_size_m", {}) or {})
    _ALIASES.update(cfg["detect"].get("aliases", {}) or {})
    _MIN_SIZE.update(cfg["detect"].get("min_size_m", {}) or {})
    _COLOURS.update(cfg["detect"].get("colour_of", {}) or {})
    _MAX_TOP.update(cfg["detect"].get("max_top_m", {}) or {})
    if cfg["detect"].get("ignore_tall_near_xy_r"):
        _IGNORE_NEAR["xyr"] = cfg["detect"]["ignore_tall_near_xy_r"]
    safe = getattr(args, "safe", None) or _safe(cfg, args.real)
    own_scene = getattr(args, "scene", None) is None
    scene = getattr(args, "scene", None) or Scene(cfg, backend=args.backend, rerun=args.rerun)
    vd.watch(safe)
    vd.status(item=args.query)
    try:
        if getattr(args, "no_view", False) and getattr(args, "first", None) is not None:
            pass  # in a task: straight from the last release to this object, no look in between
        elif args.real:
            from robot_pick.app import blend

            if not blend.run(cfg, safe, "look", [lambda a: go_view(cfg, a)]).get("ok"):  # motion.blend: one motion
                return 1
        else:
            print("SIMULATED pick: observing from where the real arm is now; moves only in the twin")
        if getattr(args, "first", None) is None and scene.self_mask is not None and \
                abs(safe.arm.state().gripper - scene.mask_gripper) > 0.05:
            safe.gripper(scene.mask_gripper)  # jaws where the self mask was made: they are not seen as an object
        if getattr(args, "scan", False) and args.real:  # the quick swipe over the whole field first
            from robot_pick.app.scan import scan_field

            voice.event("scanning")
            sw = scan_field(cfg, safe, scene, _prompts(cfg, [args.query] + ([args.into] if args.into else [])))
            print(f"scan: {len(sw.get('objects', []))} objects from {len(sw.get('frames', []))} frames"
                  + ("" if sw.get("ok") else f" (stopped: {sw.get('problems') or sw.get('status')})"))
            for so in sw.get("objects", []):
                o = so.obs
                print(f"  scan: {o.label:12s} {o.score:.2f} at ({o.centroid[0] * 100:5.1f}, {o.centroid[1] * 100:5.1f}) cm  "
                      f"top {o.top_z * 100:4.1f} cm  seen in {len(so.frames)}/{so.in_view} frames")
            if not go_view(cfg, safe).get("ok"):
                return 1
            if sw.get("objects"):  # the swipe's map is the first sighting: no second still look (saves ~9 s)
                args.first = {"objects": [(so.db_id, so.obs) for so in sw["objects"]], "scan": True}
        container = None
        PICK_CONTEXT.update(others=[], container=None, container_src=None, approach=None, tilt=0.0, tilt_dz=0.0,
                            scene=scene if args.real else None, into_name=getattr(args, "into", None))
        voice.event("picking", item=args.query)
        rc = None
        if getattr(args, "into", None) and getattr(args, "container", None) is not None:  # fixed for the whole task
            container = args.container
            PICK_CONTEXT["container"] = container
            PICK_CONTEXT["container_src"] = getattr(args, "container_src", None)
            rc = getattr(args, "first", None)
        elif getattr(args, "into", None):
            rc = getattr(args, "first", None) or scene.observe(_prompts(cfg, [args.query, args.into]))  # one look for both

            known0 = (cfg.get("into", {}).get("known_containers") or {}).get(args.into)
            last_path = ROOT / "data" / f"last_{args.into}.json"
            last_xy = None
            if last_path.is_file():
                import json as _json

                try:
                    last_xy = np.array(_json.loads(last_path.read_text())["xy"], float)
                except (ValueError, KeyError):
                    last_xy = None

            def fits(o):  # a container is a substantial object of about its known size
                if o is None or o.n_points < 1000 or max(o.size[0], o.size[1]) < 0.04:
                    return False
                if known0:
                    h, dia = float(known0["height_m"]), float(known0["diameter_m"])
                    if not (0.55 * h <= o.top_z <= 1.3 * h and 0.5 * dia <= max(o.size[0], o.size[1]) <= 1.8 * dia):
                        return False
                return True

            def solid(r):
                big = {"objects": [(i, o) for i, o in r["objects"] if fits(o)]}
                if last_xy is not None:  # prefer the one where the container was last found
                    near = {"objects": [(i, o) for i, o in big["objects"] if np.linalg.norm(o.centroid[:2] - last_xy) < 0.06]}
                    i, o = _pick(near, args.into)
                    if o is not None:
                        return i, o
                return _pick(big, args.into)

            cid, container = solid(rc)
            if container is None:  # look once more, for the container alone
                rc2 = scene.observe(_prompts(cfg, [args.into]))
                cid, container = solid(rc2)
                if container is None:
                    container = _container_from_2d(cfg, rc2, args.into)
                    cid = "2d"
            known = (cfg.get("into", {}).get("known_containers") or {}).get(args.into)
            PICK_CONTEXT["container_src"] = container
            if container is not None and known:  # its size is known: the cameras only say where it is
                import copy

                container = copy.copy(container)
                h, dia = float(known["height_m"]), float(known["diameter_m"])
                c0 = container.centroid[:2].copy()
                fit = _rim_centre(container, dia / 2)
                if fit is not None:
                    container.centroid = np.array([fit[0], fit[1], h / 2])
                container.top_z, container.size, container.yaw = h, (dia, dia, h), 0.0
                import json as _json

                last_path.parent.mkdir(parents=True, exist_ok=True)
                last_path.write_text(_json.dumps({"xy": [float(container.centroid[0]), float(container.centroid[1])],
                                                  "t": time.time()}))
                print(f"  {args.into}: using its known size ({dia * 100:.1f} cm across, {h * 100:.1f} cm high)"
                      + (f"; rim circle fit moved its centre {np.linalg.norm(container.centroid[:2] - c0) * 100:.1f} cm to "
                         f"({container.centroid[0] * 100:.1f}, {container.centroid[1] * 100:.1f}) cm" if fit is not None else ""))
            if container is None:
                print(f"pick stopped: no {args.into!r} located (see the live view)")
                voice.event("container_not_found", container=args.into)
                return 1
            print(f"container #{cid}: {container.describe()}")
            if bad := container_problem(cfg, container):
                print(f"pick stopped before touching anything: {bad}")
                voice.event("release_failed", container=args.into, reason=bad)
                return 1
            PICK_CONTEXT["container"] = container
        vd.cup(PICK_CONTEXT.get("container"), getattr(args, "into", None))
        fr = find_and_refine(cfg, safe, scene, args.query, real=args.real, first=rc or getattr(args, "first", None),
                             yaw_for=lambda o: grasp_yaw(o.yaw, o.size[0], o.size[1], _yaw(cfg)))
        if not fr["ok"]:
            print(f"pick stopped: {fr['reason']}")
            if args.real and fr.get("first") is not None:
                emotes.event(cfg, "cant_reach")
            voice.event("stopped", item=args.query, reason=fr["reason"], container=getattr(args, "into", None))
            return 1
        res = grasp_and_lift(cfg, safe, fr["close"], fr["yaw"], query=args.query, real=args.real,
                             backend=scene.cfg["detect"]["backend"], shift_m=fr["shift_m"])
        ok = res["picked"]
        if args.real and not ok:
            emotes.event(cfg, "missed" if res.get("ok") else "cant_reach")
        if ok and args.real and container is not None:
            r = put_into(cfg, safe, res["plan"], container)
            print(f"put into the {args.into}: {r.get('status')} {r.get('problems', '')}".strip())
            voice.event("in_container" if r.get("ok") else "release_failed", item=args.query, container=args.into, reason=f"{r.get('status')} {r.get('problems', '')}")
            vd.status(in_cup=args.query if r.get("ok") else None, result=f"{args.query}: {r.get('status')}")
            if r.get("ok"):
                emotes.event(cfg, "in_cup")
                return 0
            moved_away = False
            if r.get("status") != "blocked":  # stopped mid-way (a HOLD): never open the jaws up there (2026-12-06: a
                # currant fell ~13 cm in front of the cup when the next look opened them)
                if safe.arm.state().gripper >= 0.6:
                    return 1  # already let go
                print("  the release stopped mid-way: trying it once more")
                r = put_into(cfg, safe, res["plan"], PICK_CONTEXT.get("container") or container)
                print(f"put into the {args.into} (again): {r.get('status')} {r.get('problems', '')}".strip())
                voice.event("in_container" if r.get("ok") else "release_failed", item=args.query, container=args.into, reason=f"{r.get('status')} {r.get('problems', '')}")
                if r.get("ok"):
                    vd.status(in_cup=args.query, result=f"{args.query}: {r.get('status')}")
                    emotes.event(cfg, "in_cup")
                    return 0
                if safe.arm.state().gripper >= 0.6:
                    return 1
                moved_away = True  # somewhere over the table: up to the look pose first, then down where it was picked
            if any("no checked posture" in str(p_) for p_ in r.get("problems", [])):
                PICK_CONTEXT["container_unreachable"] = True  # the task stops: every pick would end the same way
            print("  could not reach the container from here: setting it back down where it was")
        if ok and args.real:  # set it down where it was (descent <= 10 %), open, straight up: ready for the next pick
            from robot_pick.arm.driver import down

            plan = res["plan"]
            if container is not None and locals().get("moved_away") and not go_view(cfg, safe).get("ok"):
                print("holding it, could not get back up to the look pose: arm held, the operator decides")
                return 1
            d = _slow(safe, lambda: safe.move_to(_pose(plan.x, plan.y, plan.z_grasp + 0.008, plan.yaw), label="set it down"))
            o = safe.gripper(1.0) if d.get("ok") else {"ok": False, "status": "not sent"}
            from robot_pick.app import blend

            if d.get("ok") and blend.enabled(cfg):  # blended: lift -> look in one motion
                u = blend.run(cfg, safe, "lift, back to look", [
                    lambda a: a.move_to(down(plan.x, plan.y, cfg["poses"]["view"][2], plan.yaw), label="lift"),
                    lambda a: go_view(cfg, a)])
            else:
                u = lift(cfg, safe, plan.yaw)
            print(f"held it; set down: {d.get('status')}, open: {o.get('status')}, lift: {u.get('status')}")
        elif ok:
            print("holding it. Put it down: arm-gripper 1 --real (opens the jaws where the arm is)")
        return 0 if ok else 1
    finally:
        if own_scene:
            scene.close()


def add_commands(sub) -> None:
    o = sub.add_parser("observe", help="stereo depth + detection -> objects in BASE -> object DB (read-only unless --view)")
    o.add_argument("--prompt", action="append", help="extra text prompt (repeatable); config detect.prompts are always used")
    o.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"], help="override detect.backend")
    o.add_argument("--view", action="store_true", help="first move to the view pose (needs --real)")
    o.add_argument("--real", action="store_true")
    o.add_argument("--watch", action="store_true", help="keep observing until Ctrl+C (live page on :8073)")
    o.add_argument("--no-open", action="store_true", help="do not open the annotated frame (saved in data/observations/)")
    o.add_argument("--rerun", action="store_true", help="also log cloud, image and object boxes to Rerun")
    sm = sub.add_parser("self-mask", help="read-only: over a clear table, mask the pixels the gripper itself covers")
    sm.add_argument("--frames", type=int, default=3)
    b = sub.add_parser("objects", help="list the object DB")
    b.add_argument("query", nargs="?", help="e.g. 'red strawberry'")
    b.add_argument("--all", action="store_true", help="include gone objects")
    b.add_argument("--clear", action="store_true", help="delete every object and observation")
    t = sub.add_parser("touch", help="hover above an object (DB id or query). Simulated unless --real")
    t.add_argument("target", help="object id, or a query like 'red strawberry'")
    t.add_argument("--clearance", type=float, default=None, help="cm above the object's top (default config touch.clearance_m)")
    t.add_argument("--real", action="store_true")
    tt = sub.add_parser("touch-test", help="P3 acceptance: 5 placements, observe, hover 2 cm above, error estimated at run time")
    tt.add_argument("--prompt", required=True, help="what to look for, e.g. 'red strawberry'")
    tt.add_argument("--n", type=int, default=5)
    tt.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    tt.add_argument("--measure", action="store_true", help="also ask for a hand measurement each trial")
    tt.add_argument("--real", action="store_true")
    tt.add_argument("--rerun", action="store_true")
    pk = sub.add_parser("pick", help="find an object, look again from above, grasp it, lift. Simulated unless --real")
    pk.add_argument("query", help="e.g. 'red clay'")
    pk.add_argument("--into", default=None, help="put it into this container (e.g. 'cup') instead of back down")
    pk.add_argument("--scan", action="store_true", help="first a quick swipe over the field (map in Rerun and the object DB)")
    pk.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    pk.add_argument("--real", action="store_true")
    pk.add_argument("--rerun", action="store_true")
    tk = sub.add_parser("task", help="put each listed object into a container, check after each pick, retry what is left")
    tk.add_argument("items", nargs="+", help="e.g. blueberry strawberry 'red currant'")
    tk.add_argument("--into", default="cup")
    tk.add_argument("--scan", action="store_true", help="start with the quick swipe over the field")
    tk.add_argument("--tries", type=int, default=3, help="attempts per object")
    tk.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    tk.add_argument("--real", action="store_true")
    tk.add_argument("--rerun", action="store_true")
    sv = sub.add_parser("serve", help="HTTP API over the robot tools on 127.0.0.1 (GET / for help). Simulated motion unless --real")
    sv.add_argument("--port", type=int, default=8030)
    sv.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    sv.add_argument("--real", action="store_true", help="tools move the REAL arm (each move asks for 'go' in this terminal)")
    sv.add_argument("--no-preload", action="store_true", help="load the cameras and models on the first call, "
                    "not at startup (GET /model/progress shows the loading)")
    sv.add_argument("--auto", action="store_true", help="with --real: moves run WITHOUT asking for 'go' (chat box: "
                    "a message alone moves the arm; Stop on the page holds it)")
    ag = sub.add_parser("agent", help="talk to Claude, which uses the robot tools. Simulated motion unless --real")
    ag.add_argument("message", nargs="*", help="e.g. grab the red ball (none: chat)")
    ag.add_argument("--chat", action="store_true", help="keep chatting after the first message")
    ag.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    ag.add_argument("--real", action="store_true", help="tools move the REAL arm (each move asks for 'go')")


def cmd_serve(cfg: dict, args) -> int:
    from robot_pick.app.api import cmd_serve as run

    return run(cfg, args)


def cmd_agent(cfg: dict, args) -> int:
    from robot_pick.agent.agent import cmd_agent as run

    return run(cfg, args)


COMMANDS = {"self-mask": cmd_self_mask, "observe": cmd_observe, "objects": cmd_objects, "touch": cmd_touch,
            "touch-test": cmd_touch_test, "pick": cmd_pick, "task": cmd_task, "serve": cmd_serve, "agent": cmd_agent}
