"""The ONE safety layer: every arm motion goes through SafeArm.move_to / gripper.

Checks, before anything moves (all numbers printed by check.describe()):
  - target tool position inside the workspace box (config safety.workspace_box)
  - target tool position inside the work-area sphere (station.yaml work-area), and the tool never
    further out along the path than that (or than where it starts, when it starts outside)
  - IK found by the arm API (which also checks self/table collision at the target and on the path)
  - every arm joint inside its URDF limit minus joint_margin_deg
  - lowest point of the tool and of every link along the joint path above the table by
    min_clearance_m (sampled with our own FK; the arm API's check is the second opinion). A link is
    measured at its frame origin, or at its centre of mass where the frame is off the part (the jaws)
  - per-joint change (max), and duration at the capped speed
Recovery route (move_to(..., recover=True), route_to_joints): when the straight joint move from an awkward
pose is blocked (a joint would turn too far, or the tool would swing out of the work area or into the
table), the arm goes to the ready pose first along a few checked moves: the tool travels the straight
line to the ready pose's tool point while the joints drift toward the ready pose. Its waypoints are
transit points, not places to work: they skip the target box/sphere and may leave a joint inside its
limit margin if it moves no closer to the limit; every path rule still holds. One confirmation covers
the whole route.
Every move that gets as far as a check is recorded as a path (joint waypoints + the tool point's
polyline, BASE frame): `paths` (the last PATH_HISTORY), `current_path()`, and on_path(path) on each
status change (the API's GET /motion/path and the Rerun view use them).
Real motion also needs real=True (the --real flag) AND a typed confirmation, unless auto=True.
While the real arm moves, SPACE (or Ctrl+C) sends HOLD: every servo's goal := its present position,
torque stays on (the arm does not drop). 't' then releases torque (the arm WILL fall: support it).
"""
from __future__ import annotations

import math
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from dataclasses import dataclass

import numpy as np

from robot_pick.arm.driver import Plan, health_problems
from robot_pick.kin.urdf_model import ARM_JOINTS, RobotModel

PATH_HISTORY = 20  # recorded paths kept for GET /motion/path
PATH_SAMPLES = 25  # waypoints per recorded path (the straight joint path the servos follow, sampled)
ROUTE_STEPS = 60  # tool-line steps of a recovery route's dense path
ROUTE_STEP_DEG = 4.0  # most any joint turns in one dense step
_UNSET = object()
STEPS_PER_RAD = 4096 / (2 * math.pi)
SPEED_MAX = 1500  # arm API clamp (steps/s)


@dataclass
class Check:
    plan: Plan
    ok: bool
    problems: list[str]
    max_delta_deg: float
    max_delta_joint: int
    duration_s: float
    min_clearance_m: float
    lowest_link: str
    speed: int
    max_work_area_m: float = math.nan  # furthest the tool gets from the work-area centre on the path
    transit: bool = False  # a recovery-route waypoint (check(..., transit=True))

    def describe(self) -> str:
        p = self.plan.target[:3, 3] * 100
        lines = [f"{'waypoint' if self.transit else 'target'} tool ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) cm   "
                 f"max joint change {self.max_delta_deg:.1f} deg (joint {self.max_delta_joint})   "
                 f"~{self.duration_s:.1f} s at speed {self.speed}   "
                 f"min clearance {self.min_clearance_m * 100:.1f} cm ({self.lowest_link})"
                 + (f"   work area: out to {self.max_work_area_m * 100:.1f} cm" if self.max_work_area_m == self.max_work_area_m else "")]
        lines += [f"  BLOCKED: {x}" for x in self.problems]
        return "\n".join(lines)


class SafeArm:
    def __init__(self, arm, model: RobotModel, cfg: dict, *, real: bool = False, auto: bool = False,
                 confirm=input, out=print, work_area=_UNSET):
        """work_area: a WorkArea, None (no sphere), or left out: station.yaml's (arm/work_area.py)."""
        if not arm.simulated and not real:
            raise ValueError("a real arm needs real=True (the --real flag)")
        s = cfg["safety"]
        self.arm, self.model, self.real, self.auto = arm, model, real and not arm.simulated, auto
        self.box = {k: tuple(v) for k, v in s["workspace_box"].items()}
        self.margin = math.radians(s.get("joint_margin_deg", 5))
        self.min_clearance = s.get("min_clearance_m", 0.01)
        self.speed = int(round(s.get("speed_fraction", 0.12) * SPEED_MAX))
        self.accel = int(s.get("accel", 4))  # x 100 steps/s^2: the ramp up and down of every move
        self.max_delta_deg = s.get("max_joint_delta_deg", 120)
        from robot_pick.arm.driver import MIN_SUPPLY_V

        self.min_supply_v = float(s.get("min_supply_v", MIN_SUPPLY_V))
        self.confirm, self.out = confirm, out
        lim = model.limits(ARM_JOINTS)
        self.lo, self.hi = lim[:, 0] + self.margin, lim[:, 1] - self.margin
        ready = (cfg.get("poses") or {}).get("ready")
        self.ready_q7 = np.radians(ready["joints_deg"][:7]) if isinstance(ready, dict) else None  # recovery target
        self.driven = False  # a real move ran this session: from then on every motor must hold torque
        self.moving = False  # a real motion is running (Ctrl+C in `serve` then sends HOLD)
        self.stopped = False  # the operator pressed Stop: every move is refused until a new request clears it
        if work_area is _UNSET:
            from robot_pick.arm.work_area import load_work_area

            work_area = load_work_area(cfg)
        self.work_area = work_area
        self.paths: deque[dict] = deque(maxlen=PATH_HISTORY)
        self._path_seq = 0
        self.on_path = None  # called with the path dict on every status change

    def health(self) -> list[str]:
        """Servo problems on the real arm (none for the twin). Checked before and after every real
        move: a servo that tripped a protection (overload, overheat, voltage) cuts its output and the
        arm sags or falls; driving on would make it worse."""
        if not self.real:
            return []
        try:
            return health_problems(self.arm.state(), expect_torque=self.driven, min_supply_v=self.min_supply_v)
        except Exception as e:  # the arm API or station is away: that is a problem too
            return [f"cannot read the arm: {e}"]

    def _fault(self, problems: list[str], when: str) -> dict:
        self.out(f"  ARM FAULT {when}:\n" + "\n".join(f"    {p}" for p in problems) +
                 f"\n  Nothing more will move. Check the arm's power supply (needs >= {self.min_supply_v:g} V) and that no joint"
                 " is pushing against something;"
                 "\n  then `uv run robot-pick arm-status` shows each motor, and `arm-goto home --real` re-enables torque.")
        return {"ok": False, "status": "motor_fault", "problems": problems}

    # -- checks ------------------------------------------------------------------------------

    def _path_clearance(self, q0: np.ndarray, q1: np.ndarray, n: int = 24) -> tuple[float, str]:
        """Lowest z of the tcp and of every moving link (RobotModel.body_points) along the straight joint path."""
        best, name = math.inf, ""
        for a in np.linspace(0, 1, n):
            for link, p in self.model.body_points(q0 + a * (q1 - q0)).items():
                if link in ("base_link", "table_surface", "Joint_01_1") or link.startswith(("ST3215_1", "ST3215_2")):
                    continue  # base, yaw link and shoulder motor sit at a fixed height by design
                if p[2] < best:
                    best, name = p[2], link
        return best, name

    def _tcp_path(self, q0: np.ndarray, q1: np.ndarray, n: int = PATH_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
        """(n, 8) joint waypoints of the straight joint path and the (n, 3) tool points on it."""
        qs = np.array([q0 + a * (q1 - q0) for a in np.linspace(0, 1, n)])
        return qs, np.array([self.model.tcp(q)[:3, 3] for q in qs])

    def check(self, plan: Plan, *, transit: bool = False) -> Check:
        """Every rule in the module docstring. transit: the goal is a recovery-route waypoint, not a place to
        work at: no target box or sphere (the path rules still keep the tool in the sphere, or no further
        out than it starts, and above the table), and a joint inside its limit margin may stay there as
        long as it moves no closer to the limit."""
        problems = []
        x, y, z = plan.target[:3, 3]
        for k, v in zip("xyz", (x, y, z)):
            lo, hi = self.box[k]
            if not transit and not lo <= v <= hi:
                problems.append(f"target {k} = {v * 100:.1f} cm outside the workspace box [{lo * 100:.0f}, {hi * 100:.0f}] cm")
        wa = self.work_area
        if wa is not None and not transit and not wa.contains(plan.target[:3, 3]):
            problems.append(f"target {wa.distance(plan.target[:3, 3]) * 100:.1f} cm from the work-area centre, outside "
                            f"its {wa.radius_m * 100:.0f} cm sphere (station.yaml work-area.radius-m)")
        if not plan.ok:
            problems.append(f"arm API refused: {plan.reason}")
            return Check(plan, False, problems, 0.0, 0, 0.0, math.nan, "", self.speed, transit=transit)
        q7 = plan.q_goal[:7]
        near = (q7 < self.lo) | (q7 > self.hi)
        if transit:  # already inside the margin at the start: fine while it moves no closer to the limit
            s7 = plan.q_start[:7]
            near &= ((q7 < self.lo) & (q7 < s7 - 1e-6)) | ((q7 > self.hi) & (q7 > s7 + 1e-6))
        for i in np.flatnonzero(near):
            problems.append(f"joint {i + 1} goal {math.degrees(q7[i]):.1f} deg within {math.degrees(self.margin):.0f} deg "
                            f"of its limit [{math.degrees(self.lo[i] - self.margin):.1f}, {math.degrees(self.hi[i] + self.margin):.1f}]")
        d = np.abs(plan.q_goal[:7] - plan.q_start[:7])
        j = int(np.argmax(d))
        dmax = math.degrees(d[j])
        if dmax > self.max_delta_deg:
            problems.append(f"joint {j + 1} would turn {dmax:.0f} deg (> {self.max_delta_deg} deg): go via an intermediate pose")
        clearance, link = self._path_clearance(plan.q_start, plan.q_goal)
        start_clear, _ = self._path_clearance(plan.q_start, plan.q_start, n=1)
        if clearance < self.min_clearance and not (start_clear < self.min_clearance and clearance >= start_clear - 1e-4):
            problems.append(f"{link} passes {clearance * 100:.1f} cm above the table (min {self.min_clearance * 100:.0f} cm)")
        far = math.nan
        if wa is not None:
            _, pts = self._tcp_path(plan.q_start, plan.q_goal)
            dist = [wa.distance(p) for p in pts]
            far = max(dist)
            # a tool already outside may come back in, but never go further out
            if far > max(wa.radius_m, dist[0]) + 1e-4:
                problems.append(f"the tool would pass {far * 100:.1f} cm from the work-area centre on the way, outside "
                                f"its {wa.radius_m * 100:.0f} cm sphere")
        duration = math.inf
        if self.speed:  # the longest joint's trapezoid (the arm API ramps the others with it)
            way, a = float(d.max() * STEPS_PER_RAD), max(self.accel, 1) * 100.0
            duration = 2 * math.sqrt(way / a) if way <= self.speed ** 2 / a else way / self.speed + self.speed / a
        return Check(plan, not problems, problems, dmax, j + 1, duration, clearance, link, self.speed, far, transit)

    # -- recovery route -----------------------------------------------------------------------

    def _joint_check(self, q_from: np.ndarray, q_to: np.ndarray, *, transit: bool = False) -> Check:
        """check() of the straight joint move q_from -> q_to (8 angles), without asking the arm API."""
        return self.check(Plan(self.model.tcp(q_to), q_from, q_to, None, True, "", {}), transit=transit)

    def _jacobian(self, q: np.ndarray, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
        """(3x7 tool-position Jacobian, tool position) by finite differences."""
        p0 = self.model.tcp(q)[:3, 3]
        J = np.zeros((3, 7))
        for i in range(7):
            dq = q.copy()
            dq[i] += eps
            J[:, i] = (self.model.tcp(dq)[:3, 3] - p0) / eps
        return J, p0

    def _dense_route(self, q0: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
        """Fine joint path q0 -> goal: the tool follows the straight line to goal's tool point (damped
        least squares) while the null space pulls the joints toward goal. A joint inside its limit margin
        only moves out of it."""
        p0, p1 = self.model.tcp(q0)[:3, 3], self.model.tcp(goal)[:3, 3]
        q, path = q0.copy(), [q0.copy()]
        step = math.radians(ROUTE_STEP_DEG)
        for k in range(1, ROUTE_STEPS + 40):
            a = min(1.0, k / ROUTE_STEPS)
            J, p = self._jacobian(q)
            Jp = J.T @ np.linalg.inv(J @ J.T + 4e-4 * np.eye(3))
            dq = Jp @ (p0 + a * (p1 - p0) - p) + (np.eye(7) - Jp @ J) @ (0.15 * (goal[:7] - q[:7]))
            dq *= min(1.0, step / max(float(np.abs(dq).max()), 1e-12))
            q = q.copy()
            q[:7] = np.clip(q[:7] + dq, np.minimum(self.lo, q[:7]), np.maximum(self.hi, q[:7]))
            path.append(q)
            if a >= 1 and np.abs(goal[:7] - q[:7]).max() < math.radians(2):
                break
        return path + [goal.copy()]

    def plan_route(self, q_start: np.ndarray, q_goal: np.ndarray) -> tuple[list[np.ndarray] | None, list[str]]:
        """(waypoints, problems) from q_start to q_goal (8 angles each; the last waypoint is q_goal):
        [q_goal] when the straight move passes check(); else a recovery route whose moves each pass
        (transit rules for all but the last); None and the straight move's problems when there is none."""
        q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
        direct = self._joint_check(q_start, q_goal)
        if direct.ok:
            return [q_goal.copy()], []
        path = self._dense_route(q_start, q_goal)
        last, route, i = len(path) - 1, [], 0
        passes = lambda a, b: self._joint_check(path[a], path[b], transit=b < last).ok  # noqa: E731
        while i < last:
            # the furthest dense point reachable in one checked move (binary search: usually 6 checks)
            if passes(i, last):
                j = last
            else:
                lo, hi = i, last
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    lo, hi = (mid, hi) if passes(i, mid) else (lo, mid)
                j = lo
                if j == i:
                    return None, direct.problems
            route.append(path[j])
            i = j
        return route, []

    def route_to_joints(self, q7, *, label: str = "") -> dict:
        """Go to a joint configuration (arm joints 1-7, rad), along a recovery route when the straight
        move is blocked (plan_route). The route is printed and confirmed once; every move is still
        checked, recorded and run like move_to_joints, and the first one that fails stops the route."""
        if s := self._stopped():
            return s
        q0 = np.asarray(self.arm.state().q, float).copy()
        goal = q0.copy()
        goal[:7] = q7
        route, _ = self.plan_route(q0, goal)
        if route is None or len(route) == 1:
            r = self.move_to_joints(q7, label=label)  # one straight move, or blocked with its own problems
            return {**r, "route": "none found" if route is None else "direct"}
        n = len(route)
        self.out(f"Recovery route to {label or 'the target'}: the straight move is blocked; going in {n} checked moves:")
        prev = q0
        for k, q in enumerate(route, 1):
            p = self.model.tcp(q)[:3, 3] * 100
            self.out(f"  {k}/{n}: joints {np.round(np.degrees(q[:7])).astype(int).tolist()} deg   "
                     f"tool ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) cm   "
                     f"max joint change {math.degrees(float(np.abs(q[:7] - prev[:7]).max())):.0f} deg")
            prev = q
        ask = f"Type 'go' to move the REAL arm along these {n} moves (anything else cancels): "
        if self.real and not self.auto and self.confirm(ask).strip().lower() != "go":
            return {"ok": False, "status": "cancelled", "route_moves": n}
        r: dict = {}
        for k, q in enumerate(route, 1):
            r = self.move_to_joints(q[:7], label=f"{label or 'route'} ({k}/{n})", transit=k < n, confirmed=True)
            if not r.get("ok"):
                return {**r, "route_moves": n, "route_stopped_at": k}
        return {**r, "route_moves": n}

    # -- motion ------------------------------------------------------------------------------

    def move_to(self, T: np.ndarray, gripper: float | None = None, *, label: str = "", recover: bool = False) -> dict:
        """Plan, check, confirm (real arm), execute with the E-stop armed. Returns a result dict.
        recover: when the move is blocked from here (not by the target itself), go to the ready pose first
        (route_to_joints) and try again from there."""
        r = self._run_plan(self.arm.plan(T, gripper), label)
        if not recover or r.get("status") != "blocked" or self.ready_q7 is None:
            return r
        if any(p.startswith("target ") for p in r.get("problems", [])):
            return r  # the pose itself is outside the box or sphere: no other start helps
        if np.abs(np.asarray(self.arm.state().q)[:7] - self.ready_q7).max() < math.radians(2):
            return r  # already at the ready pose
        self.out(f"  {label or 'the move'} is blocked from this pose: going to the ready pose first")
        via = self.route_to_joints(self.ready_q7, label=f"ready, on the way to {label}" if label else "ready")
        if not via.get("ok"):
            if via.get("status") != "blocked":
                return via
            return {**via, "problems": [f"{label or 'move'}: {p}" for p in r["problems"]] +
                    [f"and no way to the ready pose: {p}" for p in via.get("problems", [])]}
        return {**self._run_plan(self.arm.plan(T, gripper), label), "via_ready": via.get("route_moves", 1)}

    def stop(self) -> dict:
        """Stop: hold the arm where it is (torque stays on) and refuse every further move (a failing pick's
        recovery lift included) until `stopped` is cleared by the next operator request."""
        self.stopped = True
        try:
            return {"ok": True, "held": self.arm.hold()}
        except Exception as e:
            return {"ok": False, "error": f"HOLD FAILED: {e}"}

    def _stopped(self) -> dict | None:
        return {"ok": False, "status": "stopped", "problems": ["the operator pressed Stop"]} if self.stopped else None

    # -- recorded paths ------------------------------------------------------------------------

    def _record(self, plan: Plan, c: Check, label: str) -> dict:
        """A new path entry for a checked plan: what GET /motion/path returns and Rerun draws."""
        self._path_seq += 1
        qs, pts = self._tcp_path(plan.q_start, plan.q_goal)
        now = time.time()
        r = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
        path = {
            "id": self._path_seq, "label": label, "status": "planned" if c.ok else "blocked", "ok": c.ok,
            "real": self.real, "created_at": now, "updated_at": now,
            "problems": list(c.problems),
            "target": {"position_m": r(plan.target[:3, 3]), "matrix": [r(row) for row in plan.target]},
            "gripper": plan.gripper,
            "start": {"joints_rad": r(plan.q_start), "tcp_m": r(pts[0])},
            "goal": {"joints_rad": r(plan.q_goal), "tcp_m": r(pts[-1])},
            "waypoints": [{"s": round(float(a), 4), "joints_rad": r(q), "tcp_m": r(p)}
                          for a, q, p in zip(np.linspace(0, 1, len(qs)), qs, pts)],
            "tcp_path_m": [r(p) for p in pts],
            "duration_s": None if not math.isfinite(c.duration_s) else round(c.duration_s, 2),
            "max_joint_delta_deg": round(c.max_delta_deg, 1),
            "min_clearance_m": None if not math.isfinite(c.min_clearance_m) else round(c.min_clearance_m, 4),
            "max_work_area_m": None if not math.isfinite(c.max_work_area_m) else round(c.max_work_area_m, 4),
            "motion": None,
        }
        self.paths.append(path)
        self._notify(path)
        return path

    def _set_status(self, path: dict, status: str, **extra) -> None:
        path.update(status=status, updated_at=time.time(), **extra)
        self._notify(path)

    def _notify(self, path: dict) -> None:
        if self.on_path is not None:
            try:
                self.on_path(path)
            except Exception:  # drawing must never stop a move
                pass

    def current_path(self) -> dict | None:
        return self.paths[-1] if self.paths else None

    def _run_plan(self, plan: Plan, label: str = "", *, transit: bool = False, confirmed: bool = False) -> dict:
        """confirmed: the operator already said 'go' for this move (a recovery route asks once)."""
        if s := self._stopped():
            return s
        c = self.check(plan, transit=transit)
        self.out(("[SIM] " if not self.real else "[REAL] ") + (f"{label}: " if label else "") + c.describe())
        path = self._record(plan, c, label)
        if not c.ok:
            return {"ok": False, "status": "blocked", "problems": c.problems}
        if bad := self.health():
            self._set_status(path, "motor_fault", problems=bad)
            return self._fault(bad, "before this move")
        if self.real and not self.auto and not confirmed:
            self._set_status(path, "waiting_for_go")
            ans = self.confirm("Type 'go' to move the REAL arm (anything else cancels): ").strip().lower()
            if ans != "go":
                self._set_status(path, "cancelled")
                return {"ok": False, "status": "cancelled"}
        self._set_status(path, "moving")
        motion = self._run_with_estop(lambda: self.arm.execute(plan, self.speed, self.accel))
        st = motion.get("status")
        if bad := self._after_motion(motion):
            self._set_status(path, "motor_fault", problems=bad, motion=motion)
            return {**self._fault(bad, f"after this move ({st})"), "motion": motion, "check": c}
        self._set_status(path, str(st), motion=motion)
        return {"ok": st == "reached", "status": st, "motion": motion, "check": c}

    def _after_motion(self, motion: dict) -> list[str]:
        if not self.real or motion.get("status") in ("not_executed", "refused"):
            return []
        if not motion.get("torque_released"):
            self.driven = True
        return self.health()

    def move_to_joints(self, q7, *, label: str = "", transit: bool = False, confirmed: bool = False) -> dict:
        """Go to a joint configuration (arm joints 1-7, rad): its tool pose by FK, solved seeded there,
        and refused if the solution is not that configuration (within 3 deg). transit/confirmed: see
        check() and _run_plan()."""
        q = self.arm.state().q.copy()
        q[:7] = q7
        T = self.model.tcp(q)
        plan = self.arm.http.solve(T, None, self.arm.state().q, seed=q)[0] if hasattr(self.arm, "http") else self.arm.plan(T)
        if plan.ok and np.degrees(np.abs(plan.q_goal[:7] - q[:7]).max()) > 3.0:
            plan.ok, plan.reason = False, "IK did not return the requested joint configuration"
        return self._run_plan(plan, label, transit=transit, confirmed=confirmed)

    def gripper(self, open_: float) -> dict:
        if not 0.0 <= open_ <= 1.0:
            return {"ok": False, "status": "blocked", "problems": ["gripper must be 0..1"]}
        if s := self._stopped():
            return s
        if bad := self.health():
            return self._fault(bad, "before moving the gripper")
        if self.real and not self.auto:
            if self.confirm(f"Type 'go' to set the REAL gripper to {open_:.2f}: ").strip().lower() != "go":
                return {"ok": False, "status": "cancelled"}
        motion = self._run_with_estop(lambda: self.arm.set_gripper(open_, self.speed))
        if bad := self._after_motion(motion):
            return {**self._fault(bad, "after moving the gripper"), "motion": motion}
        return {"ok": motion.get("status") in ("reached", "stalled"), "status": motion.get("status"), "motion": motion}

    def _run_with_estop(self, fn) -> dict:
        """Run fn in a thread; SPACE or Ctrl+C sends hold. Simulated arms just run."""
        if not self.real:
            return fn()
        result: dict = {}

        def worker():
            try:
                result["motion"] = fn()
            except Exception as e:  # report, never leave the arm unwatched silently
                result["motion"] = {"status": "error", "detail": str(e)}

        t = threading.Thread(target=worker, daemon=True)
        self.moving = True
        t.start()
        # Keys are read only on the main thread; under `serve` the terminal loop there turns Ctrl+C into HOLD.
        fd = sys.stdin.fileno() if sys.stdin.isatty() and threading.current_thread() is threading.main_thread() else None
        self.out("  moving... " + ("SPACE = stop (hold)" if fd is not None else "Ctrl+C = stop (hold)"))
        held = released = False
        old = termios.tcgetattr(fd) if fd is not None else None
        try:
            if fd is not None:
                tty.setcbreak(fd)
            while t.is_alive():
                if fd is not None and select.select([sys.stdin], [], [], 0.05)[0]:
                    ch = sys.stdin.read(1)
                    if ch == " " and not held:
                        held = True
                        self.out("  HOLD sent: " + str(self.arm.hold()))
                        self.out("  press 't' to release torque (the arm WILL drop), anything else to keep holding")
                    elif ch == "t" and held:
                        self.out("  torque OFF: " + str(self.arm.set_torque(False)))
                        released, self.driven = True, False  # limp on purpose: not a fault
                else:
                    t.join(0.05)
        except KeyboardInterrupt:
            self.out("  HOLD sent: " + str(self.arm.hold()))
            held = True
        finally:
            if old is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        t.join(1.0)
        self.moving = False
        m = result.get("motion", {"status": "unknown"})
        if held:
            m = {**m, "status": "held"}
        if released:
            m = {**m, "torque_released": True}
        return m
