"""An offline twin for planner tests: SimArm with in-process IK instead of the arm API's solve-only POST.

SimArm plans through POST /arms/{id}/move-to (execute=false). Tests must not talk to the arm API at all,
so this keeps SimArm's behaviour (in-memory joints, `http.solve(T, gripper, q_start, seed=)`) and swaps the
HTTP solver for damped least squares on robot_pick's own FK (tests/elrobot_model.urdf): nearest solution
to the seed (the API is called with nearest=True), URDF joint limits, 0.1 mm / 0.05 deg. It does NOT do the
API's self/table collision filter; SafeArm's own checks (limits, table, meshes, work area) all still run.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from robot_pick.arm.driver import Plan, SimArm
from robot_pick.kin.urdf_model import ARM_JOINTS, RobotModel

URDF = Path(__file__).with_name("elrobot_model.urdf")
LOOK = np.radians([0, -60, 0, 30, 0, 90, 0, 0])  # config poses.look (gripper gear 0 = jaws open)
READY_DOWN = [0.0, 0.48, -0.12, -0.05, 0.0, 1.26, 0.0]  # elrobot-ik's third seed: gripper already down


def _rot_err(R_goal: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector taking R to R_goal (world frame)."""
    E = R_goal @ R.T
    c = max(-1.0, min(1.0, (np.trace(E) - 1) / 2))
    a = math.acos(c)
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    if a < 1e-9:
        return 0.5 * v
    if a > math.pi - 1e-6:  # 180 deg: axis from the symmetric part
        w, V = np.linalg.eigh((E + E.T) / 2)
        return a * V[:, np.argmax(w)]
    return a / (2 * math.sin(a)) * v


class LocalIK:
    """`_Http.solve` look-alike: (Plan, {}) solved in process."""

    def __init__(self, model: RobotModel):
        self.model = model
        self.lim = model.limits(ARM_JOINTS)
        self.calls = 0

    def _jac(self, poses: dict, p_tcp: np.ndarray) -> np.ndarray:
        J = np.zeros((6, 7))
        for i, name in enumerate(ARM_JOINTS):
            j = self.model.joints[name]
            F = poses[j.parent] @ j.T_origin
            a = F[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
            J[:3, i] = np.cross(a, p_tcp - F[:3, 3])
            J[3:, i] = a
        return J

    def _from(self, T: np.ndarray, q: np.ndarray, iters: int = 120) -> tuple[np.ndarray, float, float]:
        q = q.copy()
        q[:7] = np.clip(q[:7], self.lim[:, 0], self.lim[:, 1])
        lam = 0.02
        for _ in range(iters):
            poses = self.model.fk_all(q)
            C = poses["tcp"]
            ep = T[:3, 3] - C[:3, 3]
            er = _rot_err(T[:3, :3], C[:3, :3])
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < math.radians(0.05):
                break
            e = np.concatenate([ep, 0.1 * er])
            J = self._jac(poses, C[:3, 3])
            J[3:] *= 0.1
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            s = float(np.abs(dq).max())
            if s > 0.2:
                dq *= 0.2 / s
            q[:7] = np.clip(q[:7] + dq, self.lim[:, 0], self.lim[:, 1])
        C = self.model.tcp(q)
        return q, float(np.linalg.norm(T[:3, 3] - C[:3, 3])), float(np.linalg.norm(_rot_err(T[:3, :3], C[:3, :3])))

    def solve(self, T, gripper, q_start, execute=False, speed=None, accel=None, seed=None):
        assert not execute, "the offline twin never executes"
        self.calls += 1
        q_start = np.asarray(q_start, float).copy()
        s = np.asarray(q_start if seed is None else seed, float).copy()
        best = None
        for start7 in (s[:7], np.array(READY_DOWN), np.zeros(7)):
            q0 = s.copy()
            q0[:7] = start7
            q, ep, er = self._from(np.asarray(T, float), q0)
            if ep <= 0.003 and er <= math.radians(2):
                best = q
                break
        if best is None:
            return Plan(T, q_start, q_start, gripper, False, "unreachable: no IK solution", {}), {}
        return Plan(T, q_start, best, gripper, True, "", {}), {}


class OfflineTwin(SimArm):
    """SimArm without the arm API: in-process IK, starts at start_q."""

    def __init__(self, model: RobotModel, start_q=LOOK):
        self.model = model
        self.http = LocalIK(model)
        self.q = np.array(start_q, dtype=float)
        self.torque = True


class SaggyTwin(OfflineTwin):
    """Like the real arm under load: joints 2-4 stop `sag_deg` short of every goal (P-only servos)."""

    sag_deg = 1.0

    def execute(self, plan, speed, accel=10):
        if not plan.ok:
            return {"status": "not_executed"}
        self.q = plan.q_goal.copy()
        self.q[1:4] -= np.radians(self.sag_deg)
        return {"status": "reached"}


def twin_safe(cfg: dict, start_q=LOOK, model: RobotModel | None = None, arm_cls=OfflineTwin):
    """A SafeArm (real=False) over the offline twin, quiet."""
    from robot_pick.arm.safety import SafeArm

    model = model or RobotModel.from_file(URDF)
    return SafeArm(arm_cls(model, start_q), model, cfg, real=False, out=lambda *_: None)
