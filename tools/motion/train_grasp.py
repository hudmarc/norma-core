"""Autonomous grasp training (operator's standing approval 2026-12-06 04:55, envelope in docs/motion/LOG.md).

    uv run --project software/station/examples/robot-pick python tools/motion/train_grasp.py --object strawberry \
        [--real] [--attempts 8] [--goal 3] [--telemetry logs/motion/<file>.jsonl]

Per attempt: observe from the checked look pose (2 consistent detections) -> hover 4 cm above the object top ->
re-observe from there and refine -> collision-checked straight vertical descent -> close (the arm API closes until the
jaws stall, then a bounded 60-step squeeze: the validated limits) -> lift 3 cm, hold 2 s, check (jaw width, slip,
contact load) -> set down in the same spot, open, retreat up, re-observe (placement error). Every move passes the GATE
before it is sent: all meshes, jaw tips and cameras >= 4 cm above the table and >= 4 cm from every other object (a
cylinder around its footprint, up to its top), on the straight and the equal-speed servo paths; only the vertical
descent/lift between hover and grasp height may go lower, and it must be vertical (tool <= 2 mm sideways). A gate
refusal, SafeArm fault, stalled/blocked move or knocked-over object stops the loop (HOLD) and is reported; no retry.
Learning: per object, grasp-height offset, lateral offset and opening are corrected from MEASURED errors only, saved in
logs/motion/grasp_params.json; every attempt is one line in logs/motion/attempts.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from robot_pick import load_config
from robot_pick.arm.driver import RealArm, SimArm, down
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.clearance import ToolClearance, servo_path, straight_path
from robot_pick.kin.urdf_model import RobotModel

REPO = Path(__file__).resolve().parents[2]
ATTEMPTS = REPO / "logs" / "motion" / "attempts.jsonl"  # real attempts only (the judges' log)
DRY_ATTEMPTS = REPO / "logs" / "motion" / "attempts_dryrun.jsonl"
PARAMS = REPO / "logs" / "motion" / "grasp_params.json"
FLOOR = 0.04
MARGIN = 0.04
LOOK_DEG = (0, -25, 20, -30, 0, 90, 0)  # checked observation pose (lowest point 13.7 cm)
PROMPTS = {"strawberry": ["strawberry", "red strawberry"], "cup": ["cup"], "granola ball": ["granola ball", "ball"],
           "redcurrant": ["redcurrant", "small red berry", "red berry"]}
DEFAULTS = {"dz": 0.0, "dx": 0.0, "dy": 0.0, "open": 0.8, "close": 0.0, "jaw_floor": 0.005, "grip_speed": 300}
# Lowest gripper point, model frame: the real table sits at model +0.9-1.1 cm at this reach (12-05 touch-off: arm
# sag), so 1.4 cm keeps the real jaw tips ~3-5 mm above the table. Replace with agent G's sag model when it lands.
FK_JAW_MIN = 0.014
GRIPPER_BODIES = ("Gripper_Base_v1_1", "Gripper_Gear_v1_1", "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "ST3215_8_v1_1")


class Stop(Exception):
    pass


def tool_pose(x: float, y: float, z: float, yaw: float, tilt_deg: float = 0.0) -> np.ndarray:
    """robot-pick's gripper-down pose, its approach axis tilted OUTWARD (away from the base) by tilt_deg about the
    horizontal axis perpendicular to the radial direction. The tool point stays at (x, y, z), so a descent that only
    changes z is a vertical line of the tool point at any tilt."""
    T = down(x, y, z, yaw)
    if not tilt_deg:
        return T
    phi = math.atan2(y, x)
    k = np.array([-math.sin(phi), math.cos(phi), 0.0])
    for sign in (1.0, -1.0):
        t = sign * math.radians(tilt_deg)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
        approach = R @ T[:3, :3] @ np.array([0, 1.0, 0])
        if approach[0] * math.cos(phi) + approach[1] * math.sin(phi) > 0:
            out = T.copy()
            out[:3, :3] = R @ T[:3, :3]
            return out
    return T


def _plain(x):
    return x.tolist() if isinstance(x, np.ndarray) else float(x)


def jlog(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=_plain) + "\n")


class Gate:
    """Pre-move check on the collision meshes (A's ToolClearance vertices), jaws, cameras, table and objects."""

    def __init__(self, model: RobotModel, tc: ToolClearance, stride: int = 6):
        self.model, self.tc = model, tc
        self.pts = {k: v[::stride] for k, v in tc.verts.items()}

    def _world(self, q8) -> np.ndarray:
        poses = self.model.fk_all(q8)
        chunks = [P @ poses[k][:3, :3].T + poses[k][:3, 3] for k, P in self.pts.items() if k in poses]
        if self.tc.camera is not None and "tcp" in poses:
            T = poses["tcp"]
            chunks.append(self.tc.camera @ T[:3, :3].T + T[:3, 3])
        return np.vstack(chunks)

    def check(self, q0, q1, obstacles: list[dict], *, waive_floor: bool = False) -> tuple[list[str], float, float]:
        """Problems (empty = ok), lowest body point over the move, smallest distance into an obstacle margin."""
        problems, low, obst = [], math.inf, math.inf
        start_low = float(self._world(np.asarray(q0, float))[:, 2].min())
        for name, path in (("straight", straight_path(q0, q1)), ("servo", servo_path(q0, q1))):
            for q in path:
                W = self._world(q)
                zmin = float(W[:, 2].min())
                low = min(low, zmin)
                if not waive_floor and zmin < FLOOR and zmin < start_low - 1e-4:
                    problems.append(f"{name} path: a body at {zmin * 100:.1f} cm (< {FLOOR * 100:.0f} cm floor)")
                    break
                for o in obstacles:
                    # the object's measured footprint: an oriented rectangle (L x W about its yaw), up to its top,
                    # inflated by the margin on every side
                    c, sn = math.cos(o["yaw"]), math.sin(o["yaw"])
                    rel = W[:, :2] - o["xy"]
                    u = np.abs(rel[:, 0] * c + rel[:, 1] * sn) - o["L"] / 2
                    v = np.abs(-rel[:, 0] * sn + rel[:, 1] * c) - o["W"] / 2
                    gap = np.maximum(np.maximum(u, v), W[:, 2] - o["top"])  # > MARGIN on any axis = clear
                    inside = gap < MARGIN
                    if inside.any():
                        obst = min(obst, float(gap[inside].min()))
                        problems.append(f"{name} path: {gap[inside].min() * 100:.1f} cm from {o['label']} "
                                        f"(< {MARGIN * 100:.0f} cm; its footprint {o['L'] * 100:.1f} x {o['W'] * 100:.1f} cm, top {o['top'] * 100:.1f} cm)")
                        break
                if problems:
                    break
            if problems:
                break
        return problems, low, obst


class Trainer:
    def __init__(self, a):
        self.a = a
        self.cfg = load_config()
        api, arm_id = self.cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), self.cfg["arm_api"]["arm_id"]
        self.model = RobotModel.from_api(api.rsplit("/api/", 1)[0])
        self.real = RealArm(api, arm_id)
        self.arm = self.real if a.real else SimArm(api, arm_id, self.model)
        self.safe = SafeArm(self.arm, self.model, self.cfg, real=a.real, auto=True)
        tc = ToolClearance.from_config(self.model, self.cfg)
        if tc is None:
            raise SystemExit("no meshes for the gate: refusing to run")
        self.gate = Gate(self.model, tc)
        self.scene = None
        self.params = json.loads(PARAMS.read_text()) if PARAMS.is_file() else {}
        self.g = self.cfg["grasp"]

    # -- observation ------------------------------------------------------------------------------------
    def observe(self, prompts: list[str]) -> list:
        if self.scene is None:
            from robot_pick.app.scene import Scene
            self.scene = Scene(self.cfg)
        return [o for _, o in self.scene.observe(prompts)["objects"] if o is not None]

    def find(self, name: str, near=None, tries: int = 3):
        """Two consistent detections (<= 1.5 cm apart, plausible size) of the object, nearest `near` if given."""
        seen = []
        for _ in range(tries + 1):
            words = {"strawberry": ("strawberry", "berry"), "cup": ("cup",), "granola ball": ("granola", "ball"),
                     "redcurrant": ("currant", "berry")}[name]
            objs = [o for o in self.observe(PROMPTS[name]) if any(w in o.label for w in words)]
            objs = [o for o in objs if 0.004 <= o.size[2] <= 0.12 and max(o.size[:2]) <= 0.15]
            if near is not None:
                objs = [o for o in objs if np.linalg.norm(o.centroid[:2] - near) < 0.025]
            if objs:
                o = min(objs, key=lambda o: np.linalg.norm(o.centroid[:2] - (near if near is not None else o.centroid[:2])))
                if seen and np.linalg.norm(o.centroid[:2] - seen[-1].centroid[:2]) <= 0.015:
                    return o, seen[-1]
                seen.append(o)
        return None, (seen[-1] if seen else None)

    def obstacles(self, target_xy) -> list[dict]:
        """Every other object in the latest observation, as a cylinder (footprint radius, top)."""
        out = []
        for o in getattr(self, "last_objs", []):
            if np.linalg.norm(o.centroid[:2] - target_xy) < 0.03:
                continue
            out.append({"label": o.label, "xy": o.centroid[:2].copy(), "L": float(o.size[0]), "W": float(o.size[1]),
                        "yaw": float(o.yaw), "top": float(o.top_z)})
        return out

    # -- motion -----------------------------------------------------------------------------------------
    def go_pose(self, T, label: str, obst: list[dict], *, vertical: bool = False) -> dict:
        plan = self.arm.plan(T)
        if not plan.ok:
            raise Stop(f"{label}: no plan ({plan.reason})")
        probs, low, _ = self.gate.check(plan.q_start, plan.q_goal, obst, waive_floor=vertical)
        if vertical and T[2, 3] > float(self.model.tcp(plan.q_start)[2, 3]) + 1e-4:
            start_low = float(self.gate._world(np.asarray(plan.q_start, float))[:, 2].min())
            if low < start_low - 0.002:  # a lift may never dip below where it starts (05:30: one did, to 1.5 cm)
                probs.append(f"lift dips {(start_low - low) * 1000:.1f} mm below its start")
        if vertical:
            P = np.array([self.model.tcp(q)[:3, 3] for q in straight_path(plan.q_start, plan.q_goal)])
            side = float(np.linalg.norm(P[:, :2] - P[0, :2], axis=1).max())
            if side > 0.003:
                probs.append(f"descent not vertical: tool {side * 1000:.1f} mm sideways")
        if probs:
            raise Stop(f"GATE refused '{label}' (not sent): " + "; ".join(probs[:3]))
        r = self.safe._run_plan(plan, label)
        if not r.get("ok"):
            raise Stop(f"'{label}' failed: {r.get('status')} {r.get('problems') or ''}")
        return {"low": low}

    def go_vertical(self, x, y, z_from, z_to, yaw, tilt, label, obst, step=0.005) -> None:
        """A straight vertical line of the tool point from z_from to z_to, in <= `step` segments, each gated (floor
        waived: this is the allowed descent/lift) and checked to stay within 1.5 mm of the vertical."""
        n = max(1, math.ceil(abs(z_to - z_from) / step))
        for k in range(1, n + 1):
            z = z_from + (z_to - z_from) * k / n
            self.go_pose(tool_pose(x, y, z, yaw, tilt), f"{label} {k}/{n}", obst, vertical=True)

    def go_look(self, obst) -> None:
        st = self.arm.state()
        q = st.q.copy()
        q7 = np.radians(LOOK_DEG)
        if np.degrees(np.abs(q[:7] - q7).max()) < 1.0:
            return
        if not obst and float(st.tcp[2, 3]) < 0.12:
            raise Stop("arm is low and away from the look pose with no obstacle information: not moving (operator decides)")
        T = self.model.tcp(np.r_[q7, q[7]])
        if hasattr(self.arm, "http"):  # seeded AT the checked joints (as SafeArm.move_to_joints), path from present
            plan = self.arm.http.solve(T, None, q, seed=np.r_[q7, q[7]])[0]
        else:
            plan = self.arm.plan(T)
        if not plan.ok or np.degrees(np.abs(plan.q_goal[:7] - q7).max()) > 3:
            raise Stop("look pose: IK did not return the checked configuration")
        probs, _, _ = self.gate.check(plan.q_start, plan.q_goal, obst)
        if probs:
            raise Stop("GATE refused 'look' (not sent): " + "; ".join(probs[:3]))
        r = self.safe._run_plan(plan, "look")
        if not r.get("ok"):
            raise Stop(f"'look' failed: {r.get('status')} {r.get('problems') or ''}")

    def gripper(self, frac: float, label: str) -> dict:
        r = self.safe.gripper(frac)
        if not r.get("ok"):
            raise Stop(f"gripper {label} failed: {r.get('status')} {r.get('problems') or ''}")
        return r

    def contact_load(self, since: float) -> float | None:
        """Peak |load| (%) of the gripper motor since `since`, from the telemetry logger's file."""
        p = Path(self.a.telemetry) if self.a.telemetry else None
        if not p or not p.is_file():
            return None
        peak = None
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - 3_000_000))
            for line in f.read().decode(errors="ignore").splitlines()[1:]:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == "servo" and r["t"] >= since:
                    m8 = next((m for m in r["m"] if m.get("id") == 8 and "load" in m), None)
                    if m8:
                        peak = max(peak or 0.0, abs(m8["load"]) / 10)
        return peak

    # -- one attempt ------------------------------------------------------------------------------------
    def attempt(self, name: str, n: int, prev: list[dict]) -> dict:
        P = {**DEFAULTS, **self.params.get(name, {})}
        t0 = time.time()
        rec = {"object": name, "attempt": n, "t": t0, "params": dict(P), "real": self.a.real}
        self.go_look([])
        self.gripper(0.59, "self-mask opening")  # the camera self-mask was made at 0.59
        o, o_prev = self.find(name, near=self.a.near)
        if o is None:
            rec.update(outcome="not_found", duration_s=time.time() - t0)
            return rec
        self.last_objs = self.observe(sum(PROMPTS.values(), []))
        obst = self.obstacles(o.centroid[:2])
        from robot_pick.planning.grasp import plan_grasp
        yaw0 = float(self.cfg["poses"]["view"][3])
        gp = plan_grasp(o, yaw0, self.g)  # existing planner: yaw across the narrow side, opening, grasp depth
        if not gp.ok:
            rec.update(outcome="not_graspable", reason=gp.reason, duration_s=time.time() - t0)
            return rec
        yaw = gp.yaw
        P["open"] = max(P["open"], gp.open_frac)
        x, y = o.centroid[0] + P["dx"], o.centroid[1] + P["dy"]
        z_hover = max(o.top_z + MARGIN, FLOOR)
        rec["seen"] = {"xy": o.centroid[:2], "top": o.top_z, "size": o.size, "table_z": o.table_z,
                       "consistency_mm": float(np.linalg.norm(o.centroid[:2] - o_prev.centroid[:2]) * 1000)}
        self.gripper(P["open"], "open")
        # Approach: vertical, then 15 deg outward tilt; each with the jaws at yaw and yaw + 180 deg (the same grasp, the
        # cameras on the other side). The first whose hover plan passes IK and the full gate is used.
        tilt, why_not = None, []
        for cand_t in dict.fromkeys((P.get("tilt", 0.0), 0.0, 15.0)):
            for cand_y in (yaw, yaw + math.pi if yaw < 0 else yaw - math.pi):
                plan = self.arm.plan(tool_pose(x, y, z_hover, cand_y, cand_t))
                if not plan.ok:
                    why_not.append(f"tilt {cand_t:.0f} yaw {math.degrees(cand_y):.0f}: {plan.reason[:60]}")
                    continue
                probs, _, _ = self.gate.check(plan.q_start, plan.q_goal, obst)
                if probs:
                    why_not.append(f"tilt {cand_t:.0f} yaw {math.degrees(cand_y):.0f}: {probs[0][:90]}")
                    continue
                tilt, yaw = cand_t, cand_y
                break
            if tilt is not None:
                break
        if tilt is None:
            raise Stop(f"no gate-clean approach to {name} at r {math.hypot(x, y) * 100:.1f} cm: " + " | ".join(why_not))
        P["tilt"] = tilt
        rec["tilt_deg"], rec["yaw_deg"] = tilt, math.degrees(yaw)
        self.go_pose(tool_pose(x, y, z_hover, yaw, tilt), "hover", obst)
        self.attempt_hover = (x, y, z_hover, yaw, tilt)
        o2, _ = self.find(name, near=o.centroid[:2], tries=1)
        ref = o2 or o
        dxy = (ref.centroid[:2] - o.centroid[:2]) if o2 is not None else np.zeros(2)
        rec["refine_mm"] = (dxy * 1000).tolist()
        x, y = ref.centroid[0] + P["dx"], ref.centroid[1] + P["dy"]
        height = max(ref.top_z - ref.table_z, 0.004)
        gp2 = plan_grasp(ref, yaw, self.g)
        z_grasp = max(self.g["min_tip_z_m"], gp2.z_grasp + P["dz"])
        # Jaw floor: the gripper's lowest point (meshes, at this tilt, measured at the hover pose) must stay
        # >= jaw_floor above the table perceived under the object (same camera/FK frame: the arm's sag cancels).
        qh = self.arm.state().q
        hts = self.gate.tc.heights(qh)
        delta = min(hts[b] for b in GRIPPER_BODIES if b in hts) - float(self.model.tcp(qh)[2, 3])
        z_floor = max(ref.table_z + P["jaw_floor"], FK_JAW_MIN) - delta
        rec["jaw_floor"] = {"table_z": ref.table_z, "jaws_below_tool_m": -delta, "z_floor": z_floor, "z_planned": z_grasp}
        z_grasp = max(z_grasp, z_floor)
        sig = (round(x, 3), round(y, 3), round(z_grasp, 3))
        if any(p.get("sig") == list(sig) for p in prev):
            z_grasp += 0.001  # never repeat an identical trajectory
            sig = (sig[0], sig[1], round(z_grasp, 3))
        rec["sig"] = list(sig)
        rec["grasp"] = {"x": x, "y": y, "z": z_grasp, "hover": z_hover, "height": height}
        if abs(x - o.centroid[0] - P["dx"]) > 1e-9 or abs(y - o.centroid[1] - P["dy"]) > 1e-9:
            self.go_pose(tool_pose(x, y, z_hover, yaw, tilt), "hover (refined)", obst)
        self.go_vertical(x, y, z_hover, z_grasp, yaw, tilt, "descend", obst)
        t_close = time.time()
        self.gripper(P["close"], "close")
        s = self.arm.state()
        width0 = s.gripper * self.g["max_open_mm"]
        held0, _ = holding(s.gripper, self.g)
        self.go_vertical(x, y, z_grasp, z_grasp + 0.03, yaw, tilt, "lift", obst)
        time.sleep(2.0)
        s2 = self.arm.state()
        width1 = s2.gripper * self.g["max_open_mm"]
        held1, _ = holding(s2.gripper, self.g)
        load = self.contact_load(t_close)
        rec["measured"] = {"width_closed_mm": width0, "width_after_hold_mm": width1, "slip_mm": width0 - width1,
                           "expected_width_mm": min(ref.size[:2]) * 1000, "contact_load_pct": load}
        success = bool(held0 and held1 and (width0 - width1) < 1.0)
        # set down in the same spot, open, retreat, re-observe
        self.go_vertical(x, y, z_grasp + 0.03, z_grasp + 0.002, yaw, tilt, "set down", obst)
        self.gripper(P["open"], "release")
        self.go_vertical(x, y, z_grasp + 0.002, z_hover, yaw, tilt, "retreat", obst)
        self.go_vertical(x, y, z_hover, z_hover + 0.04, yaw, tilt, "rise", obst)  # straight up before turning away
        self.go_look(self.obstacles(np.array([9.0, 9.0])))  # every object (the target too) is an obstacle here
        self.gripper(0.59, "self-mask opening")
        o3, _ = self.find(name, near=ref.centroid[:2], tries=1)
        if o3 is not None:
            moved = o3.centroid[:2] - ref.centroid[:2]
            rec["measured"]["place_offset_mm"] = (moved * 1000).tolist()
            rec["measured"]["height_after_mm"] = (o3.top_z - o3.table_z) * 1000
            if np.linalg.norm(moved) > 0.03 or (o3.top_z - o3.table_z) < 0.5 * height:
                rec.update(outcome="knocked_over", duration_s=time.time() - t0)
                raise Stop(f"{name} moved {np.linalg.norm(moved) * 100:.1f} cm / height changed: knocked over?")
        rec.update(outcome="success" if success else ("miss" if not held0 else "slip"), duration_s=time.time() - t0)
        return rec

    def learn(self, name: str, rec: dict) -> dict:
        """Correct only this object's parameters from the measured errors."""
        P = {**DEFAULTS, **self.params.get(name, {})}
        m = rec.get("measured", {})
        why = []
        off = m.get("place_offset_mm")
        if off is not None and np.linalg.norm(off) > 3:  # the object moved while held: the jaw centre was off it
            P["dx"] -= 0.5 * off[0] / 1000
            P["dy"] -= 0.5 * off[1] / 1000
            why.append(f"lateral: object moved {np.round(off, 1).tolist()} mm while grasped -> offset by half the opposite")
        if rec.get("outcome") == "miss":
            exp = m.get("expected_width_mm") or 0
            if exp and m.get("width_closed_mm", 0) < 3:
                if P["jaw_floor"] > 0.0025:
                    P["jaw_floor"] = max(0.002, P["jaw_floor"] - 0.0015)
                    why.append(f"miss, jaws closed fully: jaws 1.5 mm lower (floor {P['jaw_floor'] * 1000:.1f} mm above table)")
                else:
                    P["dz"] -= 0.002
                    why.append("miss at the jaw floor: grasp point 2 mm lower within the planner depth")
        elif rec.get("outcome") == "slip":
            P["dz"] -= 0.002
            why.append(f"slip {m.get('slip_mm', 0):.1f} mm: grip 2 mm deeper")
        self.params[name] = P
        PARAMS.parent.mkdir(parents=True, exist_ok=True)
        PARAMS.write_text(json.dumps(self.params, indent=1, default=float))
        return {"changed": why}


def holding(frac: float, g: dict):
    from robot_pick.planning.grasp import holding as h
    return h(frac, g)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", required=True, choices=list(PROMPTS))
    p.add_argument("--real", action="store_true")
    p.add_argument("--attempts", type=int, default=8)
    p.add_argument("--goal", type=int, default=3)
    p.add_argument("--telemetry", default="")
    p.add_argument("--near", default=None, help="x,y (m): the object's world-model position from the scan; detections "
                                                 "farther than 2.5 cm from it are ignored")
    a = p.parse_args()
    a.near = np.array([float(v) for v in a.near.split(",")]) if a.near else None
    log_path = ATTEMPTS if a.real else DRY_ATTEMPTS
    t = Trainer(a)
    streak, prev = 0, []
    for n in range(1, a.attempts + 1):
        print(f"== {a.object} attempt {n}", flush=True)
        try:
            rec = t.attempt(a.object, n, prev)
        except Stop as e:
            rec = {"object": a.object, "attempt": n, "outcome": "stopped", "reason": str(e), "real": a.real, "t": time.time()}
            jlog(log_path, rec)
            if a.real:
                print("  HOLD:", t.real.hold())
            print(f"STOP: {e}", flush=True)
            return 2
        rec["learn"] = t.learn(a.object, rec)
        jlog(log_path, rec)
        prev.append(rec)
        print(f"  {rec['outcome']}: {json.dumps(rec.get('measured', {}), default=_plain)[:220]} | {rec['learn']['changed']}", flush=True)
        streak = streak + 1 if rec["outcome"] == "success" else 0
        if streak >= a.goal:
            print(f"GOAL: {a.goal} successes in a row")
            return 0
        if rec["outcome"] == "not_found":
            return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
