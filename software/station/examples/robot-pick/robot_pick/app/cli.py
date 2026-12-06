"""robot_pick command line. P0: `doctor` (read-only checks) and `viz-hello` (Rerun smoke test).

Nothing here moves the arm. Motion commands arrive in P1, behind arm/safety.py and a --real flag.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import time
import urllib.error
import urllib.request

from robot_pick import load_config, select_robot  # noqa: F401  (load_config: imported from here by callers)


def _get_json(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def doctor(cfg: dict) -> int:
    """Print what is reachable. Returns the number of failed checks."""
    failed = 0

    def report(name: str, ok: bool, detail: str) -> None:
        nonlocal failed
        failed += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")

    host, port = "127.0.0.1", int(cfg["station"]["url"].rsplit(":", 1)[1].split("/")[0])
    try:
        socket.create_connection((host, port), timeout=2).close()
        report("station", True, f"listening on {host}:{port}")
    except OSError as e:
        report("station", False, f"{host}:{port} {e}")

    api = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1")
    try:
        t0 = time.perf_counter()
        arms = _get_json(f"{api}/arms")
        ms = (time.perf_counter() - t0) * 1000
        arm = next((a for a in arms if a["id"] == cfg["arm_api"]["arm_id"]), None)
        if arm is None:
            report("arm", False, f"{cfg['arm_api']['arm_id']} not in {[a['id'] for a in arms]}")
        else:
            p = (arm.get("pose") or {}).get("position") or {}
            pos = ", ".join(f"{k}={v * 100:.1f}cm" for k, v in p.items()) or "unknown"
            report("arm", arm["calibrated"], f"{arm['id']} role={arm['role']} calibrated={arm['calibrated']} "
                                             f"torque={arm['torque_enabled']} tool at {pos} ({ms:.0f} ms)")
        cams = _get_json(f"{api}/cameras")
        report("station cameras", bool(cams), ", ".join(f"{c['name']} {c['width']}x{c['height']}" for c in cams) or "none")
    except (urllib.error.URLError, OSError) as e:
        report("arm API", False, f"{api}: {e}")

    try:
        import torch  # optional at P0
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        report("torch", True, f"{torch.__version__} device={dev}")
    except ImportError:
        print("[skip] torch: not installed in this environment (perception extra, P2)")
    return failed


def _depth(cfg: dict, args) -> int:
    import cv2
    import numpy as np

    from robot_pick.app.web import LatestImageServer
    from robot_pick.perception.camera import StereoCamera
    from robot_pick.perception.cloud import depth_to_points, voxel_downsample
    from robot_pick.perception.hand_eye import BoardSpec
    from robot_pick.perception.stereo_depth import StereoDepth, board_depth_error

    spec = BoardSpec.from_config(cfg)
    sd = StereoDepth(cfg)
    cam = StereoCamera.from_config(cfg)
    print(f"baseline {sd.rect.baseline_m * 1000:.1f} mm, rectified fx {sd.rect.K[0, 0]:.0f} px, "
          f"model {cfg['depth'].get('size', '240x320')}, depth correction "
          f"{'on (' + sd.correction.meta.get('fitted_at', '?') + ')' if sd.correction is not None else 'off'}")
    try:
        if args.cmd == "depth-check":
            got = 0
            while got < args.n:
                a, b, _ = cam.read()
                L, depth, K = sd.compute(a, b)
                r = board_depth_error(L, depth, K, spec, args.square_mm)
                if r is None:
                    print("too little of the board in the rectified left view; hold it still in view")
                    continue
                got += 1
                print(f"board at {r['board_distance_mm']:.0f} mm: median error {r['median_err_mm']:+.1f} mm, "
                      f"mean |err| {r['mean_abs_err_mm']:.1f} mm, p90 {r['p90_abs_err_mm']:.1f} mm "
                      f"({r['corners']} corners, model {sd.timings['model_ms']:.0f} ms)")
                if sd.correction is not None:
                    from robot_pick.perception.depth import depth_from_disparity

                    raw = board_depth_error(L, depth_from_disparity(sd.last_raw_disp, K[0, 0], sd.rect.baseline_m),
                                            K, spec, args.square_mm)
                    if raw is not None:
                        print(f"  without the depth correction: median {raw['median_err_mm']:+.1f} mm, "
                              f"mean |err| {raw['mean_abs_err_mm']:.1f} mm, p90 {raw['p90_abs_err_mm']:.1f} mm")
            return 0
        server = LatestImageServer(8071, title="stereo depth")
        if not args.no_rerun:
            import rerun as rr

            from robot_pick.app import viz

            viz.init(cfg["viz"]["rerun_app_id"], spawn=True, save=None)
        print("live: http://localhost:8071  (Ctrl+C stops)")
        while True:
            t = time.perf_counter()
            a, b, _ = cam.read()
            L, depth, K = sd.compute(a, b)
            vis = np.nan_to_num(np.clip((depth - 0.05) / 0.45, 0, 1), nan=1.0)
            vis = cv2.applyColorMap((255 - vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            h = 540
            view = np.hstack([cv2.resize(L, (h * L.shape[1] // L.shape[0], h)),
                              cv2.resize(vis, (h * L.shape[1] // L.shape[0], h))])
            cx, cy = L.shape[1] // 2, L.shape[0] // 2
            zc = np.nanmedian(depth[cy - 10: cy + 10, cx - 10: cx + 10])
            cv2.putText(view, f"centre {zc * 100:.1f} cm   model {sd.timings['model_ms']:.0f} ms", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            server.update(view)
            if not args.no_rerun:
                pts, cols = depth_to_points(depth, K, cv2.cvtColor(L, cv2.COLOR_BGR2RGB), stride=3)
                pts, cols = voxel_downsample(pts, cols, 0.003)
                rr.log("camera/cloud", rr.Points3D(pts, colors=cols, radii=0.0015))
            print(f"\rcycle {(time.perf_counter() - t) * 1000:5.0f} ms  model {sd.timings['model_ms']:5.0f} ms  "
                  f"centre {zc * 100:5.1f} cm", end="", flush=True)
    except KeyboardInterrupt:
        return 0
    finally:
        cam.close()


def _depth_calib(cfg: dict, args) -> int:
    """depth-calib-capture / depth-calib-solve: perception/depth_correction.py."""
    from robot_pick.perception import depth_correction as dcorr
    from robot_pick.perception.stereo_calib import Rectifier

    folder = dcorr.samples_dir()
    if args.cmd == "depth-calib-capture":
        from robot_pick.perception.camera import StereoCamera
        from robot_pick.perception.hand_eye import BoardSpec
        from robot_pick.perception.stereo_depth import StereoDepth

        if args.fresh:
            for f in list(folder.glob("*.npz")) + list(folder.glob("*_L.jpg")):
                f.unlink()
        spec = BoardSpec.from_config(cfg)
        sd = StereoDepth(cfg, correction=False)
        meta = {"model": dcorr.model_id(cfg["depth"]), "stereo_id": sd.rect.fingerprint,
                "square_mm": args.square_mm or spec.square_mm}
        cam = StereoCamera.from_config(cfg)
        try:
            n = dcorr.capture(sd, cam, spec, meta, target=args.target, square_mm=args.square_mm)
        finally:
            cam.close()
        print(f"{n} board views in {folder}; next: depth-calib-solve")
        return 0
    rect = Rectifier.load()
    model = dcorr.model_id(cfg["depth"])
    samples = dcorr.load_samples(folder)
    ok = [s for s in samples if s["meta"].get("stereo_id") == rect.fingerprint and s["meta"].get("model") == model]
    if len(ok) < len(samples):
        print(f"  {len(samples) - len(ok)} of {len(samples)} views were taken with another stereo calibration or depth "
              "net: left out (depth-calib-capture --fresh starts over)")
    try:
        corr, rep = dcorr.fit(ok, rect.fingerprint, model)
    except ValueError as e:
        print(f"cannot fit: {e}")
        return 1
    print(f"{rep['views']} views, {rep['corners']} corners ({rep['outliers_dropped']} dropped as outliers), board "
          f"{rep['board_distance_cm'][0]}-{rep['board_distance_cm'][1]} cm away; {rep['coverage']}")
    print(f"scale {rep['scale']}, offset {rep['offset_px'][0]} .. {rep['offset_px'][1]} px of disparity")
    print("corner depth error            median   median |err|   p90 |err|")
    for key, name in (("without_correction", "without correction"), ("with_correction", "with correction"),
                      ("with_correction_held_out", "with, on held-out views")):
        e = rep[key]
        print(f"  {name:26s} {e['median_mm']:+7.1f} mm {e['median_abs_mm']:9.1f} mm {e['p90_abs_mm']:9.1f} mm")
    cells = dcorr.coverage(ok, ok[0]["size"])
    if (cells > 0).mean() < 0.6:
        print("  note: the views cover little of the image; elsewhere the correction is held to the range it saw")
    if rep["with_correction_held_out"]["median_abs_mm"] >= rep["without_correction"]["median_abs_mm"] and not args.force:
        print("not saved: on views it was not fitted on, it does no better than raw depth (--force saves it anyway)")
        return 1
    path = corr.save()
    print(f"saved {path}: every depth map uses it from now on (restart serve); depth-check shows both numbers")
    return 0


def _arm(cfg: dict, args) -> int:
    import numpy as np

    from robot_pick.arm.driver import RealArm, SimArm, down
    from robot_pick.arm.safety import SafeArm
    from robot_pick.kin.urdf_model import RobotModel, rpy_of

    api, arm_id = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), cfg["arm_api"]["arm_id"]
    real = RealArm(api, arm_id)
    if args.cmd == "arm-hold":
        print(real.hold())
        return 0
    model = RobotModel.from_api(api.rsplit("/api/", 1)[0])
    if args.cmd == "arm-status":
        s = real.state()
        p = s.tcp[:3, 3] * 100
        r = np.degrees(rpy_of(s.tcp[:3, :3]))
        print(f"tool at x {p[0]:.1f}  y {p[1]:.1f}  z {p[2]:.1f} cm   rpy {r[0]:.0f} {r[1]:.0f} {r[2]:.0f} deg   "
              f"gripper {s.gripper:.2f}   torque {'on' if s.torque else 'OFF'}")
        print("joints (deg):", " ".join(f"{a:6.1f}" for a in np.degrees(s.q)))
        for m in s.motors or []:
            if m.get("voltage_v") is not None:
                print(f"  motor {m['motor']}: torque {'on ' if m['torque_enabled'] else 'OFF'}  {m['voltage_v']:4.1f} V"
                      + (f"  ERROR {m['error']}" if m.get("error") else ""))
        from robot_pick.arm.driver import health_problems

        from robot_pick.arm.driver import MIN_SUPPLY_V

        for prob in health_problems(s, expect_torque=False,
                                    min_supply_v=float(cfg["safety"].get("min_supply_v", MIN_SUPPLY_V))):
            print(f"  PROBLEM {prob}")
        lim = np.degrees(model.limits())
        for i, (a, (lo, hi)) in enumerate(zip(np.degrees(s.q[:7]), lim)):
            if not lo <= a <= hi:
                print(f"  joint {i + 1} at {a:.1f} deg is OUTSIDE its URDF limit [{lo:.1f}, {hi:.1f}]")
        if p[2] < 0:
            print("  the tool reads BELOW the table: is the arm lying down or hanging off the edge?")
        return 0
    if args.cmd == "arm-twin":
        from robot_pick.app import viz

        viz.init(cfg["viz"]["rerun_app_id"], spawn=True, save=None)
        viz.hello()
        twin = viz.ArmTwin(model, api.rsplit("/api/", 1)[0])
        print("twin running in Rerun (Ctrl+C stops)")
        try:
            while True:
                s = real.state()
                twin.log(s.q, f"z {s.tcp[2, 3] * 100:.1f} cm")
                time.sleep(0.1)
        except KeyboardInterrupt:
            return 0
    arm = real if getattr(args, "real", False) else SimArm(api, arm_id, model)
    safe = SafeArm(arm, model, cfg, real=getattr(args, "real", False))
    if args.cmd == "arm-gripper":
        r = safe.gripper(args.open)
    else:
        for name in args.pose:
            pose = cfg["poses"].get(name)
            if isinstance(pose, dict):  # along a recovery route when the straight move is blocked
                r = safe.route_to_joints(np.radians(pose["joints_deg"]), label=name)
            else:
                x, y, z, yaw = pose if pose else ([float(v) for v in name.split(",")] + [0.0])[:4]
                r = safe.move_to(down(x, y, z, yaw), label=name, recover=True)
            if not r.get("ok"):
                print(f"stopped at '{name}': {r.get('status')}")
                break
    print({k: v for k, v in r.items() if k != "check"})
    return 0 if r.get("ok") else 1


def _hand_eye(cfg: dict, args) -> int:
    from robot_pick.perception import hand_eye as he

    spec = he.BoardSpec.from_config(cfg)
    print(f"board: ChArUco {spec.squares[0]}x{spec.squares[1]} squares of {spec.square_mm:g} mm, {spec.dictionary}, "
          f"layout {'auto' if spec.legacy is None else ('legacy' if spec.legacy else 'new')} (config.yaml hand_eye_board)")
    from robot_pick.app.web import LatestImageServer
    from robot_pick.perception.stereo_calib import Rectifier

    rect = Rectifier.load()
    if args.cmd == "hand-eye-solve":
        samples = he.load_samples()
        res = he.solve(samples, rect.K, args.square_mm or spec.square_mm, spec.dictionary)
        he.save(res)
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("T_")}, indent=2))
        print(f"saved {he.hand_eye_file()}")
        return 0
    from robot_pick.perception.camera import StereoCamera

    server = LatestImageServer(8072, title="hand-eye: left camera")
    print("live view of the left camera with the board corners: http://localhost:8072")
    cam = StereoCamera.from_config(cfg)
    try:
        if args.cmd == "hand-eye-view":  # read-only: place the board, the arm does not move
            print(f"green = corners found (need >= {he.MIN_CORNERS} over 2+ rows and columns). Ctrl+C stops.")
            last = None
            try:
                while True:
                    L, _ = rect.rectify(*cam.read()[:2])
                    found = he.detect(L, spec)
                    server.update(he.draw(L, found))
                    msg = "0" if found is None else (f"{len(found.ids)}  (layout {found.squares[0]}x{found.squares[1]}"
                                                     f"{' legacy' if found.legacy else ''})")
                    if msg != last:
                        print(f"  corners: {msg}")
                        last = msg
            except KeyboardInterrupt:
                return 0

        from robot_pick.arm.driver import RealArm, down
        from robot_pick.arm.safety import SafeArm
        from robot_pick.kin.urdf_model import RobotModel, rpy_of

        api, arm_id = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), cfg["arm_api"]["arm_id"]
        model = RobotModel.from_api(api.rsplit("/api/", 1)[0])
        arm = RealArm(api, arm_id)
        safe = SafeArm(arm, model, cfg, real=True)
        if args.fresh:
            for f in he.samples_dir().glob("*"):
                f.unlink()
        if args.yaw_deg is None:  # keep the jaw turn the arm has now: the camera turns with it
            R = arm.state().tcp[:3, :3]
            if R[2, 1] > -0.9:  # tcp +Y (approach) is not pointing down
                print("The gripper is not pointing down now, so its yaw is undefined: pass --yaw-deg.")
                return 1
            yaw = rpy_of(R)[2]
        else:
            yaw = math.radians(args.yaw_deg)
        print(f"capture yaw {math.degrees(yaw):.1f} deg (jaw turn kept for every pose; --yaw-deg overrides)")
        n = he.capture(safe, cam, rect, spec, yaw=yaw, show=server.update)
        print(f"{n} samples in {he.samples_dir()}.")
        if n < 8:
            print("Fewer than 8: move the board so more of it is under the camera (hand-eye-view helps), "
                  "then run hand-eye-capture again without --fresh to add views.")
        else:
            print(f"Next: hand-eye-solve (uses {spec.square_mm:g} mm squares; --square-mm <measured> overrides)")
        h = cfg["poses"]["home"]
        safe.move_to(down(h[0], h[1], h[2], yaw), label="back home (same yaw)")
    finally:
        cam.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_pick", description="Language-driven zero-shot pick with the ElRobot.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="read-only checks: station, arm API, arm calibration, cameras, torch")
    v = sub.add_parser("viz-hello", help="log a base frame, table grid and reach arc to Rerun")
    g = v.add_mutually_exclusive_group()
    g.add_argument("--save", metavar="FILE.rrd", help="write a recording instead of opening the viewer")
    g.add_argument("--spawn", action="store_true", help="open the Rerun viewer (default)")
    sub.add_parser("calib-board", help="write calib/charuco_board.png: the ChArUco board of config hand_eye_board, "
                   "to print (only needed for a new print)")
    c = sub.add_parser("calib-capture", help="live view on :8070; auto-saves still ChArUco board pairs from both cameras")
    c.add_argument("--target", type=int, default=25, help="pairs to collect")
    c.add_argument("--fresh", action="store_true", help="delete earlier pairs first")
    s = sub.add_parser("calib-solve", help="stereo calibration from the saved pairs -> <robot calib_dir>/stereo.npz")
    s.add_argument("--square-mm", type=float, default=None,
                   help="measured size of one printed square; default config hand_eye_board.square_mm")
    s.add_argument("--rational", action="store_true", help="8-coefficient lens model (very wide lenses)")
    d = sub.add_parser("depth-live", help="rectified left | depth on :8071, point cloud to Rerun, timings")
    d.add_argument("--no-rerun", action="store_true")
    k = sub.add_parser("depth-check", help="hold the board in view: stereo depth vs true board geometry, in mm")
    k.add_argument("--square-mm", type=float, default=None, help="default config hand_eye_board.square_mm")
    k.add_argument("--n", type=int, default=5, help="measurements")
    dc = sub.add_parser("depth-calib-capture", help="optional depth correction (a warped table): live view on :8073, "
                        "saves still board views. Arm at the view pose, board flat on the table, moved around")
    dc.add_argument("--target", type=int, default=20, help="views to collect")
    dc.add_argument("--fresh", action="store_true", help="delete earlier views first")
    dc.add_argument("--square-mm", type=float, default=None, help="default config hand_eye_board.square_mm")
    ds = sub.add_parser("depth-calib-solve", help="fit the depth correction from the saved views -> "
                        "<robot calib_dir>/depth_correction.npz (used by every depth map from then on)")
    ds.add_argument("--force", action="store_true", help="save it even if it does not help on held-out views")
    for name, hlp in (("arm-status", "print the arm's joints and tool pose (read-only)"),
                      ("arm-twin", "live Rerun twin of the real arm from its joint readback (read-only)")):
        sub.add_parser(name, help=hlp)
    gt = sub.add_parser("arm-goto", help="move to a named pose (config poses). Simulated unless --real")
    gt.add_argument("pose", nargs="+", help="one or more, in order: ready | home | above_table | view | x,y,z[,yaw] (m, rad)")
    gt.add_argument("--real", action="store_true", help="move the REAL arm (asks you to type 'go')")
    gr = sub.add_parser("arm-gripper", help="open (1) .. close (0) the jaws. Simulated unless --real")
    gr.add_argument("open", type=float)
    gr.add_argument("--real", action="store_true")
    sub.add_parser("arm-hold", help="emergency stop: every servo holds where it is (torque stays on)")
    sub.add_parser("hand-eye-view", help="live left camera + board corners on :8072 (read-only) to place the board")
    he = sub.add_parser("hand-eye-capture", help="REAL arm visits ~12 poses over the board on the table; saves the views that see it")
    he.add_argument("--real", action="store_true", required=True, help="required: this moves the real arm")
    he.add_argument("--fresh", action="store_true", help="delete earlier samples first")
    he.add_argument("--yaw-deg", type=float, default=None,
                    help="jaw turn for every pose (deg); default: keep the arm's current one")
    hs = sub.add_parser("hand-eye-solve", help="camera-on-tool calibration from the samples -> <robot calib_dir>/hand_eye.npz")
    hs.add_argument("--square-mm", type=float, default=None, help="measured square size; default config hand_eye_board")
    from robot_pick.app import scene

    scene.add_commands(sub)
    for p in sub.choices.values():  # every command works on one robot profile (config.yaml robots:)
        p.add_argument("--robot", default=None, help="robot profile from config.yaml robots: (default: config "
                       "`robot:`, auto = the one whose arm is connected)")
    args = ap.parse_args(argv)
    cfg, why = select_robot(args.robot)
    if cfg.get("robots"):
        print(f"robot: {cfg['robot']} (arm {cfg['arm_api']['arm_id']}, calibration {cfg['calib_dir']}; {why})")
    if args.cmd in scene.COMMANDS:
        return scene.COMMANDS[args.cmd](cfg, args)
    if args.cmd.startswith("arm-"):
        return _arm(cfg, args)
    if args.cmd.startswith("hand-eye-"):
        return _hand_eye(cfg, args)

    if args.cmd.startswith("calib-"):
        from robot_pick.perception.hand_eye import BoardSpec

        spec = BoardSpec.from_config(cfg)
        print(f"board: ChArUco {spec.squares[0]}x{spec.squares[1]} squares of {spec.square_mm:g} mm, {spec.dictionary} "
              "(config.yaml hand_eye_board)")
    if args.cmd == "calib-board":
        from robot_pick.perception.stereo_calib import write_board

        p = write_board(spec)
        print(f"wrote {p}: print at 100 % (no 'fit to page'), glue flat to card, measure one square in mm;\n"
              f"if it is not {spec.square_mm:g} mm, set config.yaml hand_eye_board.square_mm (and marker_mm)")
        return 0
    if args.cmd == "calib-capture":
        from robot_pick.perception.camera import StereoCamera
        from robot_pick.perception.stereo_calib import capture, pairs_dir

        PAIRS_DIR = pairs_dir()
        if args.fresh:
            for f in PAIRS_DIR.glob("*.png"):
                f.unlink()
        cam = StereoCamera.from_config(cfg)
        try:
            n = capture(cam, spec, target=args.target)
        finally:
            cam.close()
        print(f"{n} pairs in {PAIRS_DIR}")
        return 0
    if args.cmd == "calib-solve":
        from robot_pick.perception.stereo_calib import solve, stereo_file

        res = solve(spec, args.square_mm, rational=args.rational)
        print(json.dumps(res, indent=2))
        print(f"saved {stereo_file()}")
        return 0
    if args.cmd in ("depth-live", "depth-check"):
        return _depth(cfg, args)
    if args.cmd.startswith("depth-calib-"):
        return _depth_calib(cfg, args)

    if args.cmd == "doctor":
        return 1 if doctor(cfg) else 0
    if args.cmd == "viz-hello":
        from robot_pick.app import viz

        viz.init(cfg["viz"]["rerun_app_id"], spawn=not args.save, save=args.save)
        n = viz.hello()
        print(f"logged {n} table points" + (f" to {args.save}" if args.save else " to the Rerun viewer"))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
