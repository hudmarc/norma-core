"""Offline reach scan: how far out can the tool point go at a given height and tilt, and what stops it?

    uv run --project software/station/examples/elrobot-ik-api python tools/motion/reach_scan.py \
        [--z 0.05] [--tilts 0,15,30,45] [--yaw -1.47] [--y 0]

For each tilt (approach axis leaning OUTWARD, away from the base, by that many degrees from vertical) the tool
point is placed at (r, y, z) for r = 3..45 cm. Each radius is checked against every constraint the real pipeline
applies, in order: IK within the URDF limits (arm API: 3 mm / 2 deg), robot-pick SafeArm's 5 deg joint margin,
collision at the target (self + table, gripper OPEN), robot-pick's workspace box and the station.yaml work-area
sphere. Where IK fails, the same target is solved WITHOUT joint limits to show which joint would have to pass
which limit and by how much. Nothing is sent anywhere.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import placo
import yaml

from elrobot_ik.kinematics.ik import IKSolver
from elrobot_ik.kinematics.model import MIMIC_JOINTS, MOTOR_JOINTS, TCP_FRAME, ElrobotModel
from elrobot_ik.kinematics.transforms import rotation_angle, rpy_to_rotation, world_to_urdf

REPO = Path(__file__).resolve().parents[2]
MARGIN = math.radians(5)


def target(r: float, y: float, z: float, tilt_deg: float, yaw: float) -> np.ndarray:
    """Tool pose: robot-pick's gripper-down (rpy(-pi/2, 0, yaw)), then the approach (+y of the tool) tilted
    outward along +x by tilt_deg (a rotation about the BASE y axis)."""
    R_down = rpy_to_rotation(-math.pi / 2, 0.0, yaw)
    t = math.radians(tilt_deg)
    Ry = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    R = Ry @ R_down
    if (R @ np.array([0, 1.0, 0]))[0] < -1e-9:  # make sure the approach leans outward (+x)
        Ry = Ry.T
        R = Ry @ R_down
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [r, y, z]
    return T


def solve_unlimited(model: ElrobotModel, T_world: np.ndarray, seeds: list[list[float]]) -> tuple[list[float], float, float]:
    """Best IK solution with the joint limits switched OFF (placo QP, same task as the arm API)."""
    T_urdf = world_to_urdf(T_world)
    best = None
    for s in seeds:
        model.set_angles(list(s[:7]) + [0.0])
        solver = placo.KinematicsSolver(model.robot)
        solver.mask_fbase(True)
        solver.enable_joint_limits(False)
        for name in [MOTOR_JOINTS[7], *MIMIC_JOINTS]:
            solver.mask_dof(name)
        solver.add_frame_task(TCP_FRAME, T_urdf).configure("tcp", "soft", 1.0, 1.0)
        solver.add_regularization_task(1e-3)
        for _ in range(300):
            solver.solve(True)
            model.robot.update_kinematics()
        Tn = model.frame_urdf(TCP_FRAME)
        pe = float(np.linalg.norm(Tn[:3, 3] - T_urdf[:3, 3]))
        ae = rotation_angle(Tn[:3, :3].T @ T_urdf[:3, :3])
        q = model.angles()
        if best is None or pe + 0.05 * ae < best[1] + 0.05 * best[2]:
            best = (q, pe, ae)
    return best


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--z", type=float, default=0.05)
    p.add_argument("--y", type=float, default=0.0)
    p.add_argument("--tilts", default="0,15,30,45")
    p.add_argument("--yaw", type=float, default=-1.47, help="jaw turn (config poses use -1.47)")
    p.add_argument("--no-box", action="store_true", help="ignore robot-pick's workspace box (to see the next limit)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(REPO / "software/station/examples/robot-pick/config.yaml"))
    box = cfg["safety"]["workspace_box"]
    st = yaml.safe_load(open(REPO / "software/station/bin/station/station.yaml")).get("work-area", {})
    wa_r, wa_c = float(st.get("radius-m", 9)), np.array(st.get("center-m", [0, 0, 0]), float)
    model = ElrobotModel()
    solver = IKSolver(model)
    lim = model.joint_limits
    print("URDF limits (deg): " + "  ".join(f"J{i + 1} [{math.degrees(l.lower):.1f}, {math.degrees(l.upper):.1f}]"
                                            for i, l in enumerate(lim[:7])))
    seed0 = [0.0] * 7 + [0.0]
    for tilt in [float(x) for x in a.tilts.split(",")]:
        print(f"\n== tilt {tilt:.0f} deg (approach leaning outward), tool point z {a.z * 100:.0f} cm, y {a.y * 100:.0f} cm")
        ok_rs, last_fail = [], {}
        prev_q = seed0
        for r in np.arange(0.03, 0.455, 0.005):
            T = target(r, a.y, a.z, tilt, a.yaw)
            fails = []
            res = solver.solve_pose(T, prev_q, accept=None, nearest=False)
            if not res.reachable:
                q_free, pe, ae = solve_unlimited(model, T, [prev_q, seed0, [0, -0.5, 0.5, 0, 0, 1.2, 0, 0]])
                over = []
                for i, (x, l) in enumerate(zip(q_free[:7], lim[:7])):
                    if x < l.lower - 1e-3:
                        over.append(f"J{i + 1} {math.degrees(x):.1f} < lower {math.degrees(l.lower):.1f} by {math.degrees(l.lower - x):.1f}")
                    elif x > l.upper + 1e-3:
                        over.append(f"J{i + 1} {math.degrees(x):.1f} > upper {math.degrees(l.upper):.1f} by {math.degrees(x - l.upper):.1f}")
                if pe > 0.003:
                    over.append(f"out of geometric reach even without limits ({pe * 1000:.0f} mm short)")
                fails.append("IK: " + ("; ".join(over) if over else f"limits-only solve also fails ({res.position_error * 1000:.0f} mm)"))
            else:
                q = list(res.angles)
                prev_q = q
                near = [f"J{i + 1} {math.degrees(x):.1f} within 5 deg of {'lower' if x - l.lower < l.upper - x else 'upper'} "
                        f"{math.degrees(l.lower if x - l.lower < l.upper - x else l.upper):.1f}"
                        for i, (x, l) in enumerate(zip(q[:7], lim[:7])) if x < l.lower + MARGIN or x > l.upper - MARGIN]
                if near:
                    fails.append("SafeArm margin: " + "; ".join(near))
                col = model.collisions(q[:7] + [0.0])
                if col.any:
                    fails.append(f"collision (jaws open): self {col.self_pairs[:2]} table {col.table_pairs[:2]}")
            x, y, z = T[:3, 3]
            for k, v in zip("xyz", (x, y, z)):
                if a.no_box:
                    break
                lo, hi = box[k]
                if not lo <= v <= hi:
                    fails.append(f"workspace box {k} = {v * 100:.1f} cm outside [{lo * 100:.0f}, {hi * 100:.0f}]")
            if np.linalg.norm(T[:3, 3] - wa_c) > wa_r:
                fails.append(f"work area: {np.linalg.norm(T[:3, 3] - wa_c) * 100:.1f} cm > {wa_r * 100:.0f} cm")
            if fails:
                last_fail[round(r, 3)] = fails
            else:
                ok_rs.append(round(r, 3))
        if not ok_rs:
            print("  no radius passes; first failures:", list(last_fail.items())[:2])
            continue
        lo_r, hi_r = min(ok_rs), max(ok_rs)
        gaps = [r for r in np.arange(lo_r, hi_r, 0.005) if round(r, 3) not in ok_rs]
        print(f"  passes: r {lo_r * 100:.1f} .. {hi_r * 100:.1f} cm" + (f" (with gaps at {[round(g * 100, 1) for g in gaps][:6]})" if gaps else ""))
        inner = round(lo_r - 0.005, 3)
        outer = round(hi_r + 0.005, 3)
        print(f"  inner stop at r {inner * 100:.1f} cm: {last_fail.get(inner, ['-'])}")
        print(f"  outer stop at r {outer * 100:.1f} cm: {last_fail.get(outer, ['-'])}")
        nxt = sorted(k for k in last_fail if k > outer)[:1]
        for k in nxt:
            print(f"     next (r {k * 100:.1f} cm): {last_fail[k]}")
    model.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
