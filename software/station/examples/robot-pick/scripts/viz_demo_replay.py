"""Replay a fake `robot-pick task blueberry strawberry "red currant" --into cup --scan` into an .rrd file, through the
same code the real run uses: viz.init (blueprint), scan.log_rerun (the sweep), Scene._log_rerun (a look),
scene.check_chain (the twin check, on the offline twin of tests/offline_twin.py: in-process IK, no HTTP) and the
viz_demo calls of scene.py. No cameras and no motion: nothing is sent to the arm. With the station API up, the arm
meshes are fetched once (GET /urdf) for the twin; --no-twin skips that.

  ROBOT_PICK_VIZ_STRICT=1 OMP_NUM_THREADS=2 python scripts/viz_demo_replay.py /tmp/demo.rrd [--no-twin]
  <venv>/lib/python3.12/site-packages/rerun_cli/Rerun.app/Contents/MacOS/Rerun /tmp/demo.rrd --port 9877
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]

import rerun as rr  # noqa: E402

from robot_pick import load_config  # noqa: E402
from robot_pick.app import scan as scan_mod  # noqa: E402
from robot_pick.app import scene as sc  # noqa: E402
from robot_pick.app import viz, viz_demo  # noqa: E402
from robot_pick.perception.objects import ObjectObs  # noqa: E402

T = [time.time() + 2.0]  # the fake clock (log_time), s: starts now, so the static-ish setup logs come first


def tick(dt: float = 0.1) -> None:
    T[0] += dt
    rr.set_time("log_time", timestamp=T[0])


def obj(label, x, y, d, h, n=800):
    return ObjectObs(label, 0.7, (0, 0, 1, 1), np.array([x, y, h / 2]), h, (d, d * 0.9, h), 0.0, (0, 0, 0), None, n,
                     cameras="LR")


FRUIT = [obj("blueberry", 0.20, 0.06, 0.012, 0.012), obj("strawberry", 0.24, -0.05, 0.03, 0.025),
         obj("red currant", 0.17, -0.10, 0.010, 0.010)]
CUP = obj("cup", 0.12, 0.15, 0.08, 0.09, n=4000)


def fake_view(T_bc):
    """A synthetic left image of the table from T_bc, its depth, and the detector output."""
    import cv2

    W, H, f = 640, 400, 420.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    L = np.full((H, W, 3), (70, 95, 120), np.uint8)
    depth = np.full((H, W), float(T_bc[2, 3]), np.float32)
    dets, pairs, located = [], [], []
    bgr = {"blueberry": (140, 60, 40), "strawberry": (40, 40, 220), "red currant": (80, 30, 200), "cup": (235, 235, 235)}
    for i, o in enumerate(FRUIT + [CUP]):
        c = np.linalg.inv(T_bc) @ np.r_[o.centroid[:2], o.top_z, 1.0]
        u, v = int(f * c[0] / c[2] + W / 2), int(f * c[1] / c[2] + H / 2)
        r = max(3, int(f * o.size[0] / 2 / c[2]))
        cv2.circle(L, (u, v), r, bgr[o.label], -1)
        cv2.circle(depth, (u, v), r, float(c[2]), -1)
        box = (u - r - 3, v - r - 3, u + r + 3, v + r + 3)
        dets.append(("L", types.SimpleNamespace(box=box, phrase=o.label, label=o.label, score=0.62 + 0.05 * i)))
        pairs.append((i + 1, o))
        located.append(o)
    both = np.hstack([L, L])
    for _, d in dets:
        cv2.rectangle(both, d.box[:2], d.box[2:], (0, 255, 255), 2)
    return {"L": L, "depth": depth, "K": K, "T_bc": T_bc, "dets": dets, "located": located, "pairs": pairs, "both": both}


def cam_pose(x, y, z):
    Tc = np.eye(4)
    Tc[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])  # looking straight down
    Tc[:3, 3] = [x, y, z]
    return Tc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="viz_demo.rrd")
    ap.add_argument("--no-twin", action="store_true", help="do not GET the arm meshes from the station API")
    a = ap.parse_args()
    cfg = load_config()
    viz.init(cfg["viz"]["rerun_app_id"], spawn=False, save=a.out)  # the real init: blueprint + viz_demo on
    viz.hello()
    tick(0)
    from offline_twin import LOOK, twin_safe

    sim = twin_safe(cfg)  # the twin check_chain plans in (offline IK)
    sc._SIM["safe"] = sim
    tc = sim.tool_clearance
    sc._SIM["pts"] = {k: V[:: max(1, len(V) // 300)] for k, V in (tc.verts.items() if tc else [])}
    sc._SIM["cam"] = tc.camera if tc is not None else None
    arm = twin_safe(cfg)  # "the real arm": an offline twin too; its moves are what the live view draws
    viz_demo.watch(arm)
    twin = None
    if not a.no_twin:
        try:
            from robot_pick.kin.urdf_model import RobotModel

            base = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1").rsplit("/api/", 1)[0]
            twin = viz.ArmTwin(RobotModel.from_api(base), base)
        except Exception as e:  # station off: no meshes
            print(f"no arm meshes ({e}): the tool point and paths only")
    gap = [40.0]

    def pose(q, g=None):  # what the live thread does each tick
        if g is not None:
            gap[0] = g
        if twin is not None:
            twin.log(q, "tcp")
        viz_demo.grip(gap_mm=gap[0])
        rr.log("plots/force/cap_pct", rr.Scalars(viz_demo.S["cap"]))

    def go(q1, n=15, g=None, label="move"):
        q0 = np.asarray(arm.arm.q, float).copy()
        q1 = np.r_[np.asarray(q1, float)[:7], q0[7]]
        arm.move_to_joints(q1[:7], label=label)  # the offline twin: recorded as a path, drawn by watch()
        for s in np.linspace(0, 1, n):
            tick()
            pose(q0 + s * (q1 - q0), g)

    viz_demo.status(items=["blueberry", "strawberry", "red currant"], into="cup", mode="REAL arm")
    viz_demo.status("scan")
    views, samples = [], []
    for k, yv in enumerate((0.10, 0.02, -0.06)):
        for _ in range(6):
            tick(0.25)
            pose(arm.arm.q)
        v = fake_view(cam_pose(0.20, yv, 0.28))
        views.append(v)
        samples.append(types.SimpleNamespace(tcp=v["T_bc"]))
    merged = [types.SimpleNamespace(obs=o, db_id=i + 1, frames=[0, 1, 2]) for i, o in enumerate(FRUIT + [CUP])]
    scan_mod.log_rerun(views, merged, samples)  # the real sweep logger (+ viz_demo.scan_views)
    viz_demo.status("look", result="scan: 4 objects mapped")
    sc.PICK_CONTEXT.update(others=FRUIT + [CUP], container=CUP, container_src=None, tilt=0.0, tilt_dz=0.0)
    viz_demo.cup(CUP)
    rounds = [("blueberry", 1, True), ("strawberry", 1, False), ("red currant", 1, True), ("strawberry", 2, True)]
    for item, att, ok in rounds:
        o = next(x for x in FRUIT if x.label == item)
        tick(0.5)
        viz_demo.status("plan", item=item, attempt=f"{att}/3")
        if att > 1:  # the retry looks closer first
            viz_demo.status("look")
            v = fake_view(cam_pose(float(o.centroid[0]), float(o.centroid[1]), 0.22))
            sc.Scene._log_rerun(None, v["L"], v["depth"], v["K"], v["T_bc"], v["pairs"], both=v["both"], dets=v["dets"])
            viz_demo.status("plan")
        z_t, yaw, bad = sc.choose_approach(cfg, arm, float(o.centroid[0]), float(o.centroid[1]), o.top_z, sc._yaw(cfg), o)
        yaw = sc._yaw(cfg) if yaw is None else yaw  # check_chain inside it drew the passing pick
        print(f"{item}: twin check {'passed' if not bad else 'FAILED: ' + bad[:200]}")
        legs = [p for p in list(sim.paths) if p.get("label") in ("above it", "hover", "grasp", "lift")][-4:]
        plan = types.SimpleNamespace(x=float(o.centroid[0]), y=float(o.centroid[1]), yaw=yaw, z_hover=o.top_z + 0.03,
                                     z_grasp=max(0.006, o.top_z - 0.006), open_frac=0.8, width_m=o.size[1])
        viz_demo.grasp(plan, o)
        qs = [np.asarray(p["goal"]["joints_rad"], float) for p in legs] if len(legs) == 4 else []
        if not qs:
            print("  (no checked joints: the arm stays)")
            qs = [np.asarray(arm.arm.q, float)] * 4
        for name, q1, n in (("hover", qs[0], 20), ("descend", qs[1], 15), ("last cm", qs[2], 10)):
            viz_demo.status(name)
            go(q1, n, label=name)
        viz_demo.status("close")
        viz_demo.grip(cap=8)
        end = (o.size[1] * 1000) if ok else 8.0
        for g in np.linspace(gap[0], 25, 12):
            tick(0.2)
            pose(arm.arm.q, g)
        viz_demo.grip(cap=6)
        for g in np.linspace(25, max(end, 8.0), 16):
            tick(0.3)
            pose(arm.arm.q, g)
            viz_demo.grip(load=2.0 + (5.5 if ok and g <= end + 1 else 0.0))
        for _ in range(5):
            tick(0.2)
            pose(arm.arm.q)
            viz_demo.grip(load=6.8 if ok else 1.5)
        viz_demo.status("lift")
        go(qs[3], 15, label="lift")
        if not ok:
            viz_demo.status(result=f"{item}: NOT PICKED (closed on nothing)")
            viz_demo.status("retreat")
            go(LOOK, 15, g=40.0, label="back to look")
            continue
        viz_demo.status(result=f"{item}: PICKED, jaws {end:.0f} mm apart")
        q_rise = LOOK.copy()
        q_drop = LOOK.copy()
        q_drop[0] = math.atan2(CUP.centroid[1], CUP.centroid[0])
        q_away = q_drop.copy()
        q_away[0] = 0.0
        viz_demo.release(sim, arm.arm.q, (q_rise, q_drop, q_away), CUP)
        for name, q1 in (("up to the look posture", q_rise), ("over the rim", q_drop)):
            viz_demo.status(name)
            go(q1, 18, label=name)
        viz_demo.frame(views[0]["L"], views[0]["depth"], views[0]["K"], cam_pose(0.12, 0.15, 0.25))  # the rim check
        viz_demo.status("let go")
        go(arm.arm.q, 6, g=min(50, end + 15), label="let go")
        viz_demo.status("away", in_cup=item, result=f"{item}: released over the rim (fall ~4 cm)")
        go(q_away, 15, label="away")
        go(LOOK, 15, g=40.0, label="back to look")
        if item == "red currant":
            viz_demo.status("check", result="check: still on the table: strawberry at (24, -5)")
            viz_demo.status(left=["strawberry"])
    viz_demo.status("done", result="task finished in 3:05: blueberry 1, strawberry 2, red currant 1 attempt(s)")
    tick(1)
    rr.disconnect()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
