"""Replay a fake `robot-pick task blueberry strawberry "red currant" --into cup` into an .rrd file, through the same
code the real run uses (viz.init's blueprint, Scene._log_rerun, viz_demo's status / plan / gripper calls), to check
the Rerun layout offline. No cameras; no motion: the arm twin (if the station API answers GET /urdf) is posed from
made-up joint angles; nothing is sent to the arm.

  OMP_NUM_THREADS=2 python scripts/viz_demo_replay.py /tmp/demo.rrd [--no-twin]
  rerun /tmp/demo.rrd --port 9877        # (any port but the live viewer's 9876)
"""
from __future__ import annotations

import argparse
import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rerun as rr  # noqa: E402

from robot_pick import load_config  # noqa: E402
from robot_pick.app import scene as sc  # noqa: E402
from robot_pick.app import viz, viz_demo  # noqa: E402
from robot_pick.perception.objects import ObjectObs  # noqa: E402

T = [1_765_000_000.0]  # the fake clock (log_time), s


def tick(dt: float = 0.1) -> None:
    T[0] += dt
    rr.set_time("log_time", timestamp=T[0])


def obj(label, x, y, d, h, colour=None, yaw=0.0, n=800):
    return ObjectObs(label, 0.7, (0, 0, 1, 1), np.array([x, y, h / 2]), h, (d, d * 0.9, h), yaw, (0, 0, 0), colour, n,
                     cameras="LR")


FRUIT = [obj("blueberry", 0.20, 0.06, 0.012, 0.012), obj("strawberry", 0.24, -0.05, 0.03, 0.025),
         obj("red currant", 0.16, -0.10, 0.010, 0.010)]
CUP = obj("cup", 0.12, 0.15, 0.08, 0.09, n=4000)


def fake_view(cfg):
    """A camera above the table looking down, a synthetic left image, its depth, and the detector output."""
    import cv2

    W, H, f = 640, 400, 420.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    T_bc = np.eye(4)
    T_bc[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])  # looking straight down, image x = -Y, y = -X
    T_bc[:3, 3] = [0.20, 0.02, 0.30]
    L = np.full((H, W, 3), (70, 95, 120), np.uint8)
    depth = np.full((H, W), 0.30, np.float32)
    dets, pairs = [], []

    def px(p):
        c = np.linalg.inv(T_bc) @ np.r_[p, 1.0]
        return int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2]), c[2]

    bgr = {"blueberry": (140, 60, 40), "strawberry": (40, 40, 220), "red currant": (80, 30, 200), "cup": (235, 235, 235)}
    for i, o in enumerate(FRUIT + [CUP]):
        u, v, z = px(o.centroid[:2].tolist() + [o.top_z])
        r = int(f * o.size[0] / 2 / z)
        cv2.circle(L, (u, v), r, bgr[o.label], -1)
        cv2.circle(depth, (u, v), r, float(T_bc[2, 3] - o.top_z), -1)
        box = (u - r - 3, v - r - 3, u + r + 3, v + r + 3)
        o.box = box
        dets.append(("L", types.SimpleNamespace(box=box, phrase=o.label, label=o.label, score=0.62 + 0.05 * i)))
        pairs.append((i + 1, o))
    both = np.hstack([L, L])
    for _, d in dets:
        cv2.rectangle(both, d.box[:2], d.box[2:], (0, 255, 255), 2)
    return L, depth, K, T_bc, pairs, both, dets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="viz_demo.rrd")
    ap.add_argument("--no-twin", action="store_true", help="do not GET the arm meshes from the station API")
    a = ap.parse_args()
    cfg = load_config()
    viz.init(cfg["viz"]["rerun_app_id"], spawn=False, save=a.out)  # the real init: blueprint + viz_demo on
    viz.hello()
    tick(0)
    model = twin = None
    if not a.no_twin:
        try:
            from robot_pick.kin.urdf_model import RobotModel

            base = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1").rsplit("/api/", 1)[0]
            model = RobotModel.from_api(base)
            twin = viz.ArmTwin(model, base)
        except Exception as e:  # station off: no twin
            print(f"no arm twin ({e}); drawing paths from straight lines")
    q_look = np.r_[np.radians(cfg["poses"]["look"]["joints_deg"]), 0.0]
    gap = [40.0]

    def pose(q, g=None):
        if g is not None:
            gap[0] = g
        if twin is not None:
            twin.log(q, "tcp")
        viz_demo.grip(gap_mm=gap[0])
        rr.log("plots/force/cap_pct", rr.Scalars(viz_demo.S["cap"]))

    def tcp(q):
        return model.tcp(q)[:3, 3] if model is not None else None

    def move(q0, q1, n=15, g=None):
        for s in np.linspace(0, 1, n):
            tick()
            pose(q0 + s * (q1 - q0), g)
        return q1

    def q_over(o, z):  # made-up joints that bring the tool roughly above o (FK draws the truth)
        q = q_look.copy()
        q[0] = math.atan2(o.centroid[1], o.centroid[0])
        reach = math.hypot(o.centroid[0], o.centroid[1])
        q[1] = math.radians(-60 + 160 * (reach - 0.10))
        q[3] = math.radians(30 + 300 * (0.12 - z))
        return q

    viz_demo.status(items=["blueberry", "strawberry", "red currant"], into="cup",
                    mode="REAL arm  -  every move checked in the digital twin first")
    viz_demo.status("scan")
    q = q_look
    for k in range(20):
        tick(0.2)
        pose(q)
    L, depth, K, T_bc, pairs, both, dets = fake_view(cfg)
    sc.Scene._log_rerun(None, L, depth, K, T_bc, pairs, both=both, dets=dets)  # the real observation logger
    viz_demo.status("look", result="scan: 4 objects mapped")
    sc.PICK_CONTEXT.update(others=FRUIT + [CUP], container=CUP, container_src=None)
    viz_demo.cup(CUP)
    rounds = [("blueberry", 1, True), ("strawberry", 1, False), ("red currant", 1, True), ("strawberry", 2, True)]
    for item, att, ok in rounds:
        o = next(x for x in FRUIT if x.label == item)
        tick(0.5)
        viz_demo.status("plan", item=item, attempt=f"{att}/3")
        sc.Scene._log_rerun(None, L, depth, K, T_bc, pairs, both=both, dets=dets)
        plan = types.SimpleNamespace(x=o.centroid[0], y=o.centroid[1], yaw=math.radians(20), z_hover=o.top_z + 0.03,
                                     z_grasp=max(0.006, o.top_z - 0.006), open_frac=0.8, width_m=o.size[1])
        qa, qh, qg = q_over(o, 0.075), q_over(o, plan.z_hover), q_over(o, plan.z_grasp)
        legs = [("above it", q, qa), ("hover", qa, qh), ("grasp", qh, qg), ("lift", qg, qa), ("back to look", qa, q_look)]
        paths = []
        for lab, q0, q1 in legs:
            pts = [tcp(q0 + s * (q1 - q0)) for s in np.linspace(0, 1, 10)] if model is not None else \
                [[plan.x, plan.y, 0.075], [plan.x, plan.y, plan.z_grasp]]
            paths.append({"label": lab, "tcp_path_m": [list(map(float, p)) for p in pts]})
        viz_demo.chain(cfg, types.SimpleNamespace(paths=paths), o, lambda: sc._keepouts(cfg, o, "out"))
        viz_demo.grasp(plan, o)
        for name, q1, n in (("hover", qa, 20), ("descend", qh, 15), ("last cm", qg, 10)):
            viz_demo.status(name)
            q = move(q, q1, n)
        viz_demo.status("close")
        viz_demo.grip(cap=8)
        end = (o.size[1] * 1000) if ok else 8.0
        for g in np.linspace(gap[0], 25, 12):
            tick(0.2)
            pose(q, g)
        viz_demo.grip(cap=6)
        for g in np.linspace(25, max(end, 8.0), 16):
            tick(0.3)
            pose(q, g)
            viz_demo.grip(load=2.0 + (5.5 if ok and g <= end + 1 else 0.0))
        for _ in range(5):
            tick(0.2)
            pose(q)
            viz_demo.grip(load=6.8 if ok else 1.5)
        viz_demo.status("lift")
        q = move(q, qa, 15)
        if not ok:
            viz_demo.status(result=f"{item}: closed on nothing (jaws at the 8 mm floor): retry after the check")
            q = move(q, q_look, 15, g=40.0)
            continue
        viz_demo.status(result=f"{item}: PICKED, jaws {end:.0f} mm apart")
        q_rise = q_look.copy()
        q_drop = q_over(CUP, 0.11)
        q_away = q_drop.copy()
        q_away[0] = 0.0
        if model is not None:
            viz_demo.release(types.SimpleNamespace(model=model), q, (q_rise, q_drop, q_away), CUP)
        for name, q1 in (("up to the look posture", q_rise), ("over the rim", q_drop)):
            viz_demo.status(name)
            q = move(q, q1, 18)
        viz_demo.status("let go")
        q = move(q, q, 6, g=min(50, end + 15))
        viz_demo.status("away", in_cup=item, result=f"put into the cup: released over the rim (fall ~4 cm)")
        q = move(q, q_away, 15)
        q = move(q, q_look, 15, g=40.0)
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
