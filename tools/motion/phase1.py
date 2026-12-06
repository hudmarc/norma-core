"""Phase 1 test harness: repeated multi-joint moves and holds, through robot-pick's SafeArm (every check stays on).

    uv run --project software/station/examples/robot-pick python tools/motion/phase1.py --log logs/motion/<file>.jsonl \
        [--cycles 5] [--hold-s 10] [--real]

Without --real it plans on the twin (the arm API's solve-only IK: nothing moves) and prints the checks. With --real it
moves the REAL arm WITHOUT a typed 'go' (SafeArm auto=True): run it only after the operator approved this exact stage.
Run telemetry_logger.py --hold-on-stop into the same --log file alongside. Stops at the first move that does not reach
its goal; never retries. Stage P1-a (approved 2026-12-06 with: target := present before every torque-on, lowest
point incl. jaw tips >= 12 cm): energize in place (HOLD), leave rest one joint at a time (J4, J2, J3), then
(up, hold, tall, hold, ready, hold) x cycles, ending HOLDING at 'up' (arm upright, least gravity load).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from robot_pick import load_config
from robot_pick.arm.driver import RealArm, SimArm, down
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.urdf_model import RobotModel


class Events:
    def __init__(self, path: str | None):
        self.f = open(path, "a", buffering=1) if path else None

    def write(self, kind: str, mid: str | None, detail: dict) -> None:
        rec = {"type": "event", "t": time.time(), "kind": kind, "id": mid, "detail": detail}
        if self.f:
            self.f.write(json.dumps(rec, separators=(",", ":"), default=float) + "\n")


def deg(q) -> list[float]:
    return [round(math.degrees(float(x)), 1) for x in q]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", default=None, help="telemetry .jsonl to append events to")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--hold-s", type=float, default=10.0)
    p.add_argument("--real", action="store_true")
    p.add_argument("--stage", default="P1-a")
    p.add_argument("--plan", default=None, help='instead of P1-a: "name:j1,..,j7;hold:SECONDS;name:..." (deg), validated '
                                                 'offline first with lowest_point.py')
    a = p.parse_args()

    cfg = load_config()
    api, arm_id = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), cfg["arm_api"]["arm_id"]
    model = RobotModel.from_api(api.rsplit("/api/", 1)[0])
    real = RealArm(api, arm_id)
    arm = real if a.real else SimArm(api, arm_id, model)
    safe = SafeArm(arm, model, cfg, real=a.real, auto=True)
    ev = Events(a.log)
    rest = real.state().q.copy()
    print(f"{'REAL' if a.real else 'SIM'} stage {a.stage}: rest joints {deg(rest[:7])}")
    r = [math.degrees(x) for x in rest[:7]]
    J = lambda *d: np.radians(d)  # noqa: E731
    ready, tall, up = J(0, -30, 30, 0, 0, 0, 0), J(0, -15, 15, 0, 0, 0, 0), J(0, 0, 0, 0, 0, 0, 0)
    # Leave the folded rest pose along the STRAIGHT joint path to `ready`, in small steps: 8 x 5 % then 6 x 10 %.
    # Today's executor drives one speed for all joints, so a single big move does not follow its checked path (the
    # all-at-once move dips a jaw to 1.7 cm on its executed path); small steps keep every executed segment within
    # ~1 mm of the straight line. Checked offline (tools/motion/lowest_point.py, collision meshes, jaws, cameras): the
    # arm's lowest point rises 6.6 -> 13.3 cm and never drops; the gripper starts at 8.4 cm (it hangs low at rest),
    # dips at most 1 mm in step 1, is >= 12 cm from step 6 on and 17-18 cm in every cycle pose.
    if a.plan:  # an explicit, offline-validated joint plan replaces the P1-a sequence
        plan = []
        for item in a.plan.split(";"):
            name, val = item.split(":")
            plan.append(("hold", "hold", float(val)) if name == "hold" else (name, "joints", J(*[float(x) for x in val.split(",")])))
        a.cycles = 0
    fr = [0.08 + 0.05 * k for k in range(8)] + [k / 10 for k in range(5, 11)]  # 1st step 8 %: J2 off its 5 deg limit margin
    if not a.plan:
        plan = [(f"leave rest {f:.0%}", "joints", rest[:7] + (ready - rest[:7]) * f) for f in fr]
    for _ in range(a.cycles):  # load ladder: hold the lower-load pose, then the higher one; J2+J3 move together
        plan += [("tall", "joints", tall), ("hold", "hold", "tall"), ("ready", "joints", ready), ("hold", "hold", "ready")]
    if not a.plan:
        plan += [("tall", "joints", tall)]  # end holding in the lower-load pose ('up' is outside the workspace box)
    ev.write("note", None, {"stage": a.stage, "real": a.real, "cycles": a.cycles, "hold_s": a.hold_s,
                            "rest_deg": deg(rest[:7]), "speed": safe.speed})
    if a.real:
        # The user's rule: before every torque-on, the target := present position in the same step. On these servos
        # a goal write IS the torque-on, so HOLD (goal := present on every motor) energizes the arm in place.
        print("  energize in place: HOLD (goal := present) ->", real.hold())
        time.sleep(0.5)
        st = real.state()
        off = [m["motor"] for m in st.motors or [] if not m.get("torque_enabled")]
        moved = float(np.degrees(np.abs(st.q[:7] - rest[:7]).max()))
        ev.write("note", None, {"energized": not off, "torque_off": off, "moved_deg": round(moved, 2)})
        if off or moved > 2.0:
            print(f"  STOP: after HOLD torque off on {off}, moved {moved:.1f} deg")
            return 3
        safe.driven = True  # from here on every motor must keep torque (a drop is a fault)
    n_ok = 0
    for name, kind, target in plan:
        if kind == "hold":
            secs = target if isinstance(target, float) else a.hold_s
            ev.write("note", None, {"hold_start": target, "s": secs})
            print(f"  hold {secs:.0f} s")
            if a.real:
                time.sleep(secs)
                if bad := safe.health():
                    ev.write("fault", None, {"rule": "health", "problems": bad})
                    print("  FAULT during hold:", bad)
                    return 2
            ev.write("note", None, {"hold_end": target})
            continue
        mid = uuid.uuid4().hex[:8]
        q0 = arm.state().q
        if a.real and not arm.state().torque:  # never let the executor energize: torque must already be on
            ev.write("fault", mid, {"rule": "torque_off", "label": name})
            print(f"  STOP before '{name}': a motor lost torque")
            return 2
        ev.write("move_start", mid, {"stage": a.stage, "label": name, "q_start_rad": [float(x) for x in q0],
                                     "speed": safe.speed, "accel": 10})
        t0 = time.time()
        r = safe.move_to_joints(target, label=name) if kind == "joints" else safe.move_to(target, label=name)
        c = r.get("check")
        detail = {"status": r.get("status"), "duration_ms": round((time.time() - t0) * 1000),
                  "problems": r.get("problems"), "label": name}
        if c is not None:
            detail.update({"q_goal_rad": [float(x) for x in c.plan.q_goal], "pred_min_clearance_m": c.min_clearance_m,
                           "lowest_link": c.lowest_link, "max_delta_deg": c.max_delta_deg,
                           "target_xyz": [float(x) for x in c.plan.target[:3, 3]]})
        if r.get("motion"):
            detail["motion"] = {k: v for k, v in r["motion"].items() if isinstance(v, (int, float, str, bool))}
        ev.write("move_end", mid, detail)
        if not r.get("ok"):
            print(f"  STOPPED at '{name}': {r.get('status')} {r.get('problems') or ''}")
            ev.write("fault", mid, {"rule": "move", "status": r.get("status"), "problems": r.get("problems")})
            return 1
        n_ok += 1
    print(f"done: {n_ok} moves reached; the arm is HOLDING at 'tall' (torque on)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
