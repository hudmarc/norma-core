"""P3 commands: observe the table, list the object DB, hover over an object, and the touch test.

  observe      stereo pair -> depth -> detect (config detect.backend) -> localize in BASE -> object DB
  objects      list the object DB
  touch        hover 2 cm above an object (DB id or a query like "red strawberry"); simulated unless --real
  touch-test   the P3 acceptance: 5 placements, each observed, hovered over and measured by hand

All motion goes through SafeArm. Moves to an object are "lift-over": above it at the view height
first, then straight down to the hover height.
"""
from __future__ import annotations

import csv
import math
import time

import numpy as np

from robot_pick import ROOT

LIVE_PORT = 8073
TOUCH_CSV = ROOT / "data" / "touch_test.csv"


def _yaw(cfg: dict) -> float:
    return float(cfg["poses"]["view"][3])


class Scene:
    """Cameras + depth + detector + object DB + the arm's pose: one observation at a time."""

    def __init__(self, cfg: dict, *, backend: str | None = None, live: bool = True, rerun: bool = False):
        from robot_pick.arm.driver import RealArm
        from robot_pick.memory.db import ObjectDB
        from robot_pick.perception.camera import StereoCamera
        from robot_pick.perception.detect import make_detector
        from robot_pick.perception.hand_eye import load_T_tool_cam
        from robot_pick.perception.stereo_depth import StereoDepth

        if backend:
            cfg = {**cfg, "detect": {**cfg["detect"], "backend": backend}}
        self.cfg = cfg
        api = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1")
        self.arm = RealArm(api, cfg["arm_api"]["arm_id"])  # read-only here: state() for the camera pose
        self.T_tool_cam = load_T_tool_cam()
        self.depth = StereoDepth(cfg)
        print(f"detector: {cfg['detect']['backend']} (loading...)")
        self.detector = make_detector(cfg)
        self.cam = StereoCamera.from_config(cfg)
        self.db = ObjectDB()
        from robot_pick.perception.objects import load_self_mask

        self.self_mask, self.mask_gripper = load_self_mask()
        if self.self_mask is None:
            print("WARNING: no self mask (calib/self_mask.npz): the jaws may be taken for objects. Run self-mask.")
        self.server = None
        if live:
            from robot_pick.app.web import LatestImageServer

            self.server = LatestImageServer(LIVE_PORT, title="robot_pick: observe")
            print(f"last observation, annotated: http://localhost:{LIVE_PORT}")
        self.rerun = rerun
        if rerun:
            from robot_pick.app import viz

            viz.init(cfg["viz"]["rerun_app_id"], spawn=True, save=None)
            viz.hello()

    def close(self) -> None:
        self.cam.close()

    def camera_pose(self):
        s = self.arm.state()
        return s, s.tcp @ self.T_tool_cam

    def observe(self, prompts: list[str], *, settle_s: float = 0.3) -> dict:
        import cv2

        from robot_pick.perception.detect import nms
        from robot_pick.perception.objects import annotate, draw_reach, localize, should_be_visible, table_footprint

        time.sleep(settle_s)
        for _ in range(3):  # drop frames buffered while the arm was moving
            self.cam.read()
        s0, T_bc = self.camera_pose()
        a, b, _ = self.cam.read()
        s1, _ = self.camera_pose()
        moved = np.linalg.norm(s1.tcp[:3, 3] - s0.tcp[:3, 3])
        t0 = time.perf_counter()
        L, depth, K = self.depth.compute(a, b)
        t1 = time.perf_counter()
        dets = nms(self.detector.detect(L, prompts))
        t2 = time.perf_counter()
        min_score = self.cfg["detect"].get("min_score", 0.1)
        max_frac = self.cfg["detect"].get("max_box_frac", 0.4)  # Grounding DINO sometimes boxes the whole scene
        area = L.shape[0] * L.shape[1]
        dets = [d for d in dets if d.score >= min_score
                and (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) <= max_frac * area]
        max_z = s0.tcp[2, 3] - 0.01  # below the jaw tips: the jaws hang into the view
        if self.self_mask is not None and abs(s0.gripper - self.mask_gripper) > 0.15:
            print(f"  note: gripper at {s0.gripper:.2f}, the self mask was made at {self.mask_gripper:.2f}: "
                  "the jaws may be outside the mask")
        located = [localize(d, L, depth, K, T_bc, max_z=max_z, ignore=self.self_mask) for d in dets]
        obs = [o for o in located if o is not None]
        ids = iter(self.db.record(obs, should_see=lambda p: should_be_visible(p, T_bc, K, depth), camera=T_bc))
        pairs = [(next(ids), o) if o is not None else (None, None) for o in located]
        img = annotate(L, dets, pairs)
        draw_reach(img, T_bc, K, *self.cfg["touch"]["reach_r_m"])
        cv2.imwrite(str(ROOT / "data" / "observe_last.jpg"), img)
        if self.server:
            self.server.update(img)
        if self.rerun:
            self._log_rerun(L, depth, K, T_bc, pairs)
        return {"image": L, "depth": depth, "K": K, "T_base_cam": T_bc, "tool": s0.tcp, "detections": dets,
                "objects": pairs, "footprint": table_footprint(T_bc, K, depth.shape), "moved_m": moved,
                "ms": {"depth": (t1 - t0) * 1000, "detect": (t2 - t1) * 1000}}

    def _log_rerun(self, L, depth, K, T_bc, pairs) -> None:
        import cv2
        import rerun as rr

        from robot_pick.perception.cloud import depth_to_points, transform, voxel_downsample

        pts, cols = depth_to_points(depth, K, cv2.cvtColor(L, cv2.COLOR_BGR2RGB), stride=4, z_max=0.5)
        pts, cols = voxel_downsample(transform(pts, T_bc), cols, 0.003)
        rr.log("world/scene", rr.Points3D(pts, colors=cols, radii=0.0015))
        rr.log("world/camera", rr.Transform3D(translation=T_bc[:3, 3], mat3x3=T_bc[:3, :3]))
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=K, resolution=[L.shape[1], L.shape[0]]))
        rr.log("world/camera/image", rr.Image(cv2.cvtColor(L, cv2.COLOR_BGR2RGB)))
        objs = [(i, o) for i, o in pairs if o is not None]
        if objs:
            rr.log("world/objects", rr.Boxes3D(
                centers=[[o.centroid[0], o.centroid[1], o.top_z / 2] for _, o in objs],
                half_sizes=[[o.size[0] / 2, o.size[1] / 2, max(o.size[2], 0.002) / 2] for _, o in objs],
                rotation_axis_angles=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=o.yaw) for _, o in objs],
                labels=[f"#{i} {o.label}" for i, o in objs]))


def print_observation(r: dict) -> None:
    fp = r["footprint"] * 100
    print(f"camera sees the table between ({', '.join(f'({x:.0f}, {y:.0f})' for x, y in fp)}) cm   "
          f"depth {r['ms']['depth']:.0f} ms, detect {r['ms']['detect']:.0f} ms")
    if r["moved_m"] > 0.002:
        print(f"  WARNING: the arm moved {r['moved_m'] * 1000:.0f} mm during the capture")
    if not r["detections"]:
        print("  nothing detected")
    for d, (oid, o) in zip(r["detections"], r["objects"]):
        if o is None:
            print(f"  {d.label:18s} {d.score:4.2f}  box {[int(v) for v in d.box]}: no 3D points above the table "
                  "(flat, on the jaws, or out of depth range), not stored")
        else:
            print(f"  #{oid:<3d} {o.describe()}")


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


def lift(cfg: dict, safe) -> dict:
    from robot_pick.arm.driver import down

    T = safe.arm.state().tcp
    return safe.move_to(down(T[0, 3], T[1, 3], cfg["poses"]["view"][2], _yaw(cfg)), label="lift")


def _pick(r: dict, query: str | None):
    """The best located observation for the query (or overall), with its DB id."""
    from robot_pick.perception.detect import split_query

    cands = [(i, o) for i, o in r["objects"] if o is not None]
    if query:
        colours, noun = split_query(query)
        cands = [(i, o) for i, o in cands
                 if (not noun or noun in o.label) and (not colours or o.colour in colours or colours & set(o.label.split()))]
    return max(cands, key=lambda io: io[1].score, default=(None, None))


# -- commands ------------------------------------------------------------------------------------

def cmd_observe(cfg: dict, args) -> int:
    if args.view and not args.real:
        print("--view moves the arm: add --real")
        return 1
    scene = Scene(cfg, backend=args.backend, rerun=args.rerun)
    try:
        if args.view and not go_view(cfg, _safe(cfg, True)).get("ok"):
            return 1
        r = scene.observe(_prompts(cfg, args.prompt))
        print_observation(r)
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


def cmd_touch_test(cfg: dict, args) -> int:
    """P3 acceptance. Per trial: view pose -> you place the object -> observe -> hover 2 cm above it ->
    you measure -> lift. Pass: every horizontal error <= 2 cm."""
    if not args.real:
        print("the touch test moves the real arm: add --real")
        return 1
    safe = _safe(cfg, True)
    scene = Scene(cfg, backend=args.backend, rerun=args.rerun)
    TOUCH_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not TOUCH_CSV.exists()
    rows = []
    try:
        with open(TOUCH_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["time", "backend", "query", "trial", "object_id", "label", "x_cm", "y_cm", "top_cm",
                            "hover_target_z_cm", "reached_x_cm", "reached_y_cm", "reached_z_cm",
                            "measured_horizontal_cm", "measured_gap_cm"])
            for trial in range(1, args.n + 1):
                print(f"\n=== trial {trial}/{args.n} ===")
                if not go_view(cfg, safe).get("ok"):
                    print("could not reach the view pose; stopping")
                    break
                _, T_bc = scene.camera_pose()
                from robot_pick.perception.objects import table_footprint

                fp = table_footprint(T_bc, scene.depth.rect.K, (1080, 1920)) * 100
                lo, hi = cfg["touch"]["reach_r_m"]
                print(f"put it {lo * 100:.0f}-{hi * 100:.0f} cm from the base's rotation axis, in front "
                      "(between the light blue arcs in the live view)")
                print(f"the camera sees the table between {', '.join(f'({x:.0f}, {y:.0f})' for x, y in fp)} cm "
                      f"(x forward, y left). Live view: http://localhost:{LIVE_PORT}")
                if input(f"Place the {args.prompt} at a new spot in view, hands clear, then Enter (q quits): ").strip() == "q":
                    break
                r = scene.observe(_prompts(cfg, [args.prompt]))
                print_observation(r)
                oid, o = _pick(r, args.prompt)
                if o is None:
                    print(f"no {args.prompt!r} located; trial skipped (move it, or check the live view)")
                    continue
                print(f"target #{oid}: {o.describe()}")
                r_obj = math.hypot(o.centroid[0], o.centroid[1])
                lo, hi = cfg["touch"]["reach_r_m"]
                if not lo <= r_obj <= hi:
                    print(f"  it is {r_obj * 100:.1f} cm from the base axis, outside the hover band "
                          f"{lo * 100:.0f}-{hi * 100:.0f} cm (light blue arcs in the live view): move it closer in")
                    continue
                clearance = cfg["touch"]["clearance_m"]
                h = hover_over(cfg, safe, np.array([o.centroid[0], o.centroid[1], o.top_z]), clearance)
                if not h.get("ok"):
                    print(f"hover not reached ({h.get('status')}); trial skipped")
                    lift(cfg, safe)
                    continue
                time.sleep(0.5)
                reached = safe.arm.state().tcp[:3, 3]
                print(f"tool reached ({reached[0] * 100:.1f}, {reached[1] * 100:.1f}, {reached[2] * 100:.1f}) cm "
                      f"(target ({o.centroid[0] * 100:.1f}, {o.centroid[1] * 100:.1f}, {(o.top_z + clearance) * 100:.1f}))")
                print("Measure from the point midway between the jaw tips:")
                dxy = _ask_float("  horizontal distance to the object's centre, cm (Enter = skip): ")
                gap = _ask_float("  vertical gap down to the object's top, cm (Enter = skip): ")
                row = [time.strftime("%Y-%m-%d %H:%M:%S"), scene.cfg["detect"]["backend"], args.prompt, trial, oid,
                       o.label, *(round(v * 100, 1) for v in (o.centroid[0], o.centroid[1], o.top_z, o.top_z + clearance)),
                       *(round(v * 100, 1) for v in reached), dxy, gap]
                w.writerow(row)
                f.flush()
                rows.append(row)
                lift(cfg, safe)
    finally:
        scene.close()
    return _touch_summary(rows)


def _ask_float(prompt: str):
    while True:
        s = input(prompt).strip().replace(",", ".")
        if not s:
            return ""
        try:
            return float(s)
        except ValueError:
            print("  a number in cm, e.g. 0.8")


def _touch_summary(rows: list) -> int:
    print(f"\n=== touch test: {len(rows)} trials (saved to {TOUCH_CSV}) ===")
    meas = [r[13] for r in rows if r[13] != ""]
    for r in rows:
        print(f"  trial {r[3]}: object at ({r[6]}, {r[7]}) cm, top {r[8]} cm -> horizontal {r[13]} cm, gap {r[14]} cm")
    if not meas:
        print("no measurements entered: not judged")
        return 1
    ok = len(meas) >= 5 and max(meas) <= 2.0
    print(f"horizontal error: mean {np.mean(meas):.1f} cm, max {max(meas):.1f} cm over {len(meas)} measured -> "
          f"{'PASS' if ok else 'NOT PASSED'} (need 5 trials, each <= 2 cm)")
    return 0 if ok else 1


def add_commands(sub) -> None:
    o = sub.add_parser("observe", help="stereo depth + detection -> objects in BASE -> object DB (read-only unless --view)")
    o.add_argument("--prompt", action="append", help="extra text prompt (repeatable); config detect.prompts are always used")
    o.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"], help="override detect.backend")
    o.add_argument("--view", action="store_true", help="first move to the view pose (needs --real)")
    o.add_argument("--real", action="store_true")
    o.add_argument("--watch", action="store_true", help="keep observing until Ctrl+C")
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
    tt = sub.add_parser("touch-test", help="P3 acceptance: 5 placements, observe, hover 2 cm above, measure by hand")
    tt.add_argument("--prompt", required=True, help="what to look for, e.g. 'red strawberry'")
    tt.add_argument("--n", type=int, default=5)
    tt.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    tt.add_argument("--real", action="store_true")
    tt.add_argument("--rerun", action="store_true")


COMMANDS = {"self-mask": cmd_self_mask, "observe": cmd_observe, "objects": cmd_objects, "touch": cmd_touch, "touch-test": cmd_touch_test}
