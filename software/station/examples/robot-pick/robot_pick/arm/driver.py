"""ArmInterface over the elrobot-ik HTTP API, as a real arm or a simulated twin.

Both plan the same way: the API's IK solve-only mode (execute=false), which also checks self- and
table collisions at the target and along a straight joint path. RealArm then executes on the
servos; SimArm only updates its in-memory joints. Nothing here bypasses arm/safety.py: callers go
through SafeArm.

Poses are 4x4 transforms of the tool point (tcp) in BASE. "Gripper down" = rpy(-pi/2, 0, yaw).
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

from robot_pick.kin.urdf_model import make_T, rot_rpy, rpy_of


def down(x: float, y: float, z: float, yaw: float = 0.0) -> np.ndarray:
    """Tool pose with the gripper pointing straight down, jaws turned `yaw` about the vertical."""
    return make_T(rot_rpy(-math.pi / 2, 0.0, yaw), [x, y, z])


@dataclass
class ArmState:
    q: np.ndarray  # (8,) motor angles in rad: joints 1-7 + gripper gear
    tcp: np.ndarray  # 4x4 tool pose in BASE
    gripper: float  # 0 closed .. 1 open
    torque: bool
    calibrated: bool
    t: float
    motors: list = None  # per motor (1..8): {"motor", "torque_enabled", "voltage_v", "error"}; real arm only


@dataclass
class Plan:
    target: np.ndarray  # 4x4 requested tool pose
    q_start: np.ndarray  # (8,)
    q_goal: np.ndarray  # (8,)
    gripper: float | None
    ok: bool
    reason: str  # "" when ok; else the API error code/detail
    raw: dict


MIN_SUPPLY_V = 10.0  # the follower arm runs at 12 V; below this the servos brown out


def health_problems(state: ArmState, *, expect_torque: bool) -> list[str]:
    """What is wrong with the servos right now, in words (empty = healthy). expect_torque: the arm was
    driven this session, so a motor without torque has switched itself off (overload, brownout)."""
    out = []
    for m in state.motors or []:
        i = m.get("motor")
        if m.get("error"):
            out.append(f"motor {i}: {m['error']}")
        v = m.get("voltage_v")
        if v is not None and 0 < v < MIN_SUPPLY_V:
            out.append(f"motor {i}: supply {v:.1f} V (needs ~12 V: power supply sagging or off)")
        elif v is not None and v == 0:
            out.append(f"motor {i}: no supply voltage reading")
        if expect_torque and m.get("torque_enabled") is False:
            out.append(f"motor {i}: torque switched OFF (the joint is limp)")
    return out


class ApiError(RuntimeError):
    def __init__(self, status: int, body: dict):
        self.status, self.body = status, body
        super().__init__(f"{status} {body.get('error')}: {body.get('detail')}")


class _Http:
    def __init__(self, base: str, arm_id: str):
        self.base, self.arm_id = base.rstrip("/"), arm_id

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> dict | list:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"{self.base}{path}", data=data, method=method,
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            try:
                payload = json.load(e)
            except Exception:
                payload = {"error": "http_error", "detail": str(e)}
            raise ApiError(e.code, payload) from None

    def state(self) -> ArmState:
        arms = self.call("GET", "/arms")
        a = next((a for a in arms if a["id"] == self.arm_id), None)
        if a is None:
            raise RuntimeError(f"arm {self.arm_id} not on the station: {[x['id'] for x in arms]}")
        if not a["calibrated"]:
            raise RuntimeError(f"arm {self.arm_id} is not calibrated (start the station from software/station/bin/station)")
        p, r = a["pose"]["position"], a["pose"]["rpy"]
        return ArmState(np.array([j["angle_rad"] for j in a["joints"]]),
                        make_T(rot_rpy(r["roll"], r["pitch"], r["yaw"]), [p["x"], p["y"], p["z"]]),
                        a["gripper"], a["torque_enabled"], a["calibrated"], time.time(),
                        [{k: j.get(k) for k in ("motor", "torque_enabled", "voltage_v", "error")} for j in a["joints"]])

    def solve(self, T: np.ndarray, gripper: float | None, q_start: np.ndarray, execute: bool = False,
              speed: int | None = None, accel: int | None = None, seed: np.ndarray | None = None) -> tuple[Plan, dict]:
        """IK via the API, seeded at `seed` (default q_start) and keeping the nearest solution."""
        roll, pitch, yaw = rpy_of(T[:3, :3])
        body = {"position": dict(zip("xyz", map(float, T[:3, 3]))),
                "orientation": {"rpy": {"roll": roll, "pitch": pitch, "yaw": yaw}}, "execute": execute,
                "seed_rad": [float(a) for a in (q_start if seed is None else seed)], "nearest": True}
        if gripper is not None:
            body["gripper"] = float(gripper)
        if speed is not None:
            body["speed"], body["accel"] = int(speed), int(accel or 10)
        try:
            r = self.call("POST", f"/arms/{self.arm_id}/move-to", body)
        except ApiError as e:
            if e.status in (409, 422, 500):
                return Plan(T, q_start, q_start, gripper, False, f"{e.body.get('error')}: {e.body.get('detail')}", e.body), {}
            raise
        q = np.array(r["joint_angles_rad"])
        return Plan(T, q_start, q, gripper, bool(r["reachable"]), "" if r["reachable"] else "unreachable", r), r


    def goals(self, q7, speed: int, accel: int, wait: bool, after_ticket: int | None = None,
              gripper: float | None = None, sync: bool = True) -> dict:
        """POST /goals: joint goals for motors 1-7, synchronized; wait=False returns once written (blending).
        after_ticket: the previous goals' ticket (refused with 409 if a HOLD or anything else came in between)."""
        body = {"joints_rad": [float(a) for a in list(q7)[:7]], "speed": int(speed), "accel": int(accel), "wait": bool(wait)}
        if after_ticket is not None:
            body["after_ticket"] = int(after_ticket)
        if gripper is not None:  # the jaws move to this opening during the segment; omitted: not written at all
            body["gripper"] = float(gripper)
        if not sync:  # every joint at `speed` (the equal-speed path) instead of arriving together
            body["sync"] = False
        return self.call("POST", f"/arms/{self.arm_id}/goals", body, timeout=60.0 if wait else 10.0)


class RealArm:
    """The physical arm. Construct only via SafeArm (or tests)."""

    simulated = False

    def __init__(self, api_url: str, arm_id: str):
        self.http = _Http(api_url, arm_id)

    def state(self) -> ArmState:
        return self.http.state()

    def plan(self, T: np.ndarray, gripper: float | None = None) -> Plan:
        return self.http.solve(T, gripper, self.state().q)[0]

    def execute(self, plan: Plan, speed: int, accel: int = 10) -> dict:
        """Moves the arm. The API re-solves seeded at the checked goal (so it drives that same solution)
        and re-checks the path from the live joints."""
        p, r = self.http.solve(plan.target, plan.gripper, plan.q_start, execute=True, speed=speed, accel=accel,
                               seed=plan.q_goal)
        if not p.ok:
            return {"status": "refused", "detail": p.reason}
        drift = float(np.degrees(np.abs(p.q_goal[:7] - plan.q_goal[:7]).max()))
        if drift > 2.0:  # cannot happen silently: report it
            return {**(r.get("motion") or {}), "warning": f"executed solution differs from the checked one by {drift:.1f} deg"}
        return r.get("motion", {}) or {"status": "not_executed"}

    def send_goals(self, q7, speed: int, accel: int = 10, wait: bool = False, after_ticket: int | None = None,
                   gripper: float | None = None, sync: bool = True) -> dict:
        """Joint goals (motors 1-7) through POST /goals: {"motion": {"status": "sent"|...}, "ticket", "duration_s", ...};
        on a refusal (409/422/500) {"motion": {"status": "refused"}, "detail": ...}."""
        try:
            return self.http.goals(q7, speed, accel, wait, after_ticket, gripper, sync)
        except ApiError as e:
            if e.status in (409, 422, 500):
                return {"motion": {"status": "refused"}, "detail": f"{e.body.get('error')}: {e.body.get('detail')}"}
            raise

    def set_gripper(self, open_: float, speed: int = 300, max_load_pct: float | None = None) -> dict:
        body = {"open": float(open_), "speed": speed}
        if max_load_pct is not None:  # grip force cap: the servo's torque limit for this move
            body["max_load_pct"] = float(max_load_pct)
        return self.http.call("POST", f"/arms/{self.http.arm_id}/gripper", body)["motion"]

    def hold(self) -> dict:
        return self.http.call("POST", f"/arms/{self.http.arm_id}/hold", {}, timeout=5.0)

    def set_torque(self, enabled: bool) -> dict:
        return self.http.call("POST", f"/arms/{self.http.arm_id}/torque", {"enabled": bool(enabled)})


class SimArm:
    """A kinematic twin: plans with the real API's IK (solve-only), "moves" instantly in memory.

    Starts at the real arm's joints if the API is up (start_q overrides).
    """

    simulated = True

    def __init__(self, api_url: str, arm_id: str, model, start_q: np.ndarray | None = None):
        self.http, self.model = _Http(api_url, arm_id), model
        self.q = np.array(start_q if start_q is not None else self.http.state().q, dtype=float)
        self.torque = True

    def _gripper_fraction(self) -> float:
        lo, hi = 0.0, 2.2026  # rev_motor_08 range (rad); gear angle 0 = open
        return float(np.clip(1 - (self.q[7] - lo) / (hi - lo), 0, 1))

    def state(self) -> ArmState:
        return ArmState(self.q.copy(), self.model.tcp(self.q), self._gripper_fraction(), self.torque, True, time.time())

    def plan(self, T: np.ndarray, gripper: float | None = None) -> Plan:
        # Seeded at the twin's own joints, so chained simulated moves plan like the real arm would.
        p, _ = self.http.solve(T, gripper, self.q.copy())
        if gripper is None and p.ok:
            p.q_goal[7] = self.q[7]
        return p

    def execute(self, plan: Plan, speed: int, accel: int = 10) -> dict:
        if not plan.ok:
            return {"status": "not_executed"}
        self.q = plan.q_goal.copy()
        return {"status": "reached", "duration_ms": 0, "simulated": True}

    def send_goals(self, q7, speed: int, accel: int = 10, wait: bool = False, after_ticket: int | None = None,
                   gripper: float | None = None, sync: bool = True) -> dict:
        self.q[:7] = np.asarray(q7, float)[:7]
        if gripper is not None:
            self.q[7] = (1 - float(gripper)) * 2.2026
        return {"motion": {"status": "reached" if wait else "sent", "simulated": True}, "duration_s": 0.0}

    def set_gripper(self, open_: float, speed: int = 300, max_load_pct: float | None = None) -> dict:
        self.q[7] = (1 - float(open_)) * 2.2026
        return {"status": "reached", "simulated": True}

    def hold(self) -> dict:
        return {"held": True, "simulated": True}

    def set_torque(self, enabled: bool) -> dict:
        self.torque = bool(enabled)
        return {"torque_enabled": self.torque, "simulated": True}
