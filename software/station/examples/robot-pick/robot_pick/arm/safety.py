"""The ONE safety layer: every arm motion goes through SafeArm.move_to / gripper.

Checks, before anything moves (all numbers printed by check.describe()):
  - target tool position inside the workspace box (config safety.workspace_box)
  - target tool position inside the work-area sphere (station.yaml work-area), and the tool never
    further out along the path than that (or than where it starts, when it starts outside)
  - IK found by the arm API (which also checks self/table collision at the target and on the path)
  - every arm joint inside its URDF limit minus joint_margin_deg
  - lowest point of the tool and of every link along the joint path above the table by
    min_clearance_m (sampled with our own FK; the arm API's check is the second opinion)
  - per-joint change (max), and duration at the capped speed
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

    def describe(self) -> str:
        p = self.plan.target[:3, 3] * 100
        lines = [f"target tool ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) cm   "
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
        self.speed = int(round(s.get("speed_fraction", 0.2) * SPEED_MAX))
        self.max_delta_deg = s.get("max_joint_delta_deg", 120)
        self.max_delta_by_joint = np.full(7, float(self.max_delta_deg))  # per joint: base turn and wrist roll may do more
        for jn, v in (s.get("max_joint_delta_deg_by_joint") or {}).items():
            self.max_delta_by_joint[int(jn) - 1] = float(v)
        self.confirm, self.out = confirm, out
        lim = model.limits(ARM_JOINTS)
        self.lo, self.hi = lim[:, 0] + self.margin, lim[:, 1] - self.margin
        self.driven = False  # a real move ran this session: from then on every motor must hold torque
        self.moving = False  # a real motion is running (Ctrl+C in `serve` then sends HOLD)
        self.stopped = False  # the operator pressed Stop: every move is refused until a new request clears it
        self.halted = False  # HOLD was sent during the motion in flight: a blended motion sends nothing more
        if work_area is _UNSET:
            from robot_pick.arm.work_area import load_work_area

            work_area = load_work_area(cfg)
        self.work_area = work_area
        self.paths: deque[dict] = deque(maxlen=PATH_HISTORY)
        self._path_seq = 0
        self.on_path = None  # called with the path dict on every status change
        # >>> clearance hook (kin/clearance.py, 2026-12-06): link meshes, jaw tips, cameras, servo path
        from robot_pick.kin.clearance import ToolClearance

        self.tool_clearance = ToolClearance.from_config(model, cfg)  # None: meshes missing, origins only
        # <<< clearance hook

    def health(self) -> list[str]:
        """Servo problems on the real arm (none for the twin). Checked before and after every real
        move: a servo that tripped a protection (overload, overheat, voltage) cuts its output and the
        arm sags or falls; driving on would make it worse."""
        if not self.real:
            return []
        try:
            return health_problems(self.arm.state(), expect_torque=self.driven)
        except Exception as e:  # the arm API or station is away: that is a problem too
            return [f"cannot read the arm: {e}"]

    def _fault(self, problems: list[str], when: str) -> dict:
        self.out(f"  ARM FAULT {when}:\n" + "\n".join(f"    {p}" for p in problems) +
                 "\n  Nothing more will move. Check the 12 V supply and that no joint is pushing against something;"
                 "\n  then `uv run robot-pick arm-status` shows each motor, and `arm-goto home --real` re-enables torque.")
        return {"ok": False, "status": "motor_fault", "problems": problems}

    # -- checks ------------------------------------------------------------------------------

    def _path_clearance(self, q0: np.ndarray, q1: np.ndarray, n: int = 24) -> tuple[float, str]:
        """Lowest z of the tcp and of every moving link origin along the straight joint path."""
        best, name = math.inf, ""
        for a in np.linspace(0, 1, n):
            poses = self.model.fk_all(q0 + a * (q1 - q0))
            for link, T in poses.items():
                if link in ("base_link", "table_surface", "Joint_01_1") or link.startswith(("ST3215_1", "ST3215_2")):
                    continue  # base, yaw link and shoulder motor sit at a fixed height by design
                if T[2, 3] < best:
                    best, name = T[2, 3], link
        return best, name

    def _tcp_path(self, q0: np.ndarray, q1: np.ndarray, n: int = PATH_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
        """(n, 8) joint waypoints of the straight joint path and the (n, 3) tool points on it."""
        qs = np.array([q0 + a * (q1 - q0) for a in np.linspace(0, 1, n)])
        return qs, np.array([self.model.tcp(q)[:3, 3] for q in qs])

    def check(self, plan: Plan) -> Check:
        problems = []
        x, y, z = plan.target[:3, 3]
        for k, v in zip("xyz", (x, y, z)):
            lo, hi = self.box[k]
            if not lo <= v <= hi:
                problems.append(f"target {k} = {v * 100:.1f} cm outside the workspace box [{lo * 100:.0f}, {hi * 100:.0f}] cm")
        wa = self.work_area
        if wa is not None and not wa.contains(plan.target[:3, 3]):
            problems.append(f"target {wa.distance(plan.target[:3, 3]) * 100:.1f} cm from the work-area centre, outside "
                            f"its {wa.radius_m * 100:.0f} cm sphere (station.yaml work-area.radius-m)")
        if not plan.ok:
            problems.append(f"arm API refused: {plan.reason}")
            return Check(plan, False, problems, 0.0, 0, 0.0, math.nan, "", self.speed)
        q7 = plan.q_goal[:7]
        for i in np.flatnonzero((q7 < self.lo) | (q7 > self.hi)):
            problems.append(f"joint {i + 1} goal {math.degrees(q7[i]):.1f} deg within {math.degrees(self.margin):.0f} deg "
                            f"of its limit [{math.degrees(self.lo[i] - self.margin):.1f}, {math.degrees(self.hi[i] + self.margin):.1f}]")
        d = np.abs(plan.q_goal[:7] - plan.q_start[:7])
        j = int(np.argmax(d))
        dmax = math.degrees(d[j])
        over = np.degrees(d) - self.max_delta_by_joint
        if over.max() > 0:
            jo = int(np.argmax(over))
            problems.append(f"joint {jo + 1} would turn {math.degrees(d[jo]):.0f} deg (> {self.max_delta_by_joint[jo]:.0f} deg): "
                            f"go via an intermediate pose")
        clearance, link = self._path_clearance(plan.q_start, plan.q_goal)
        start_clear, _ = self._path_clearance(plan.q_start, plan.q_start, n=1)
        if clearance < self.min_clearance and not (start_clear < self.min_clearance and clearance >= start_clear - 1e-4):
            problems.append(f"{link} passes {clearance * 100:.1f} cm above the table (min {self.min_clearance * 100:.0f} cm)")
        # >>> clearance hook (kin/clearance.py, 2026-12-06): second opinion on meshes, jaw tips, cameras
        if self.tool_clearance is not None:
            tc = self.tool_clearance.move(plan.q_start, plan.q_goal, self.min_clearance)
            problems += tc.problems
            clearance, link = (tc.min_clearance_m, tc.lowest) if tc.min_clearance_m < clearance else (clearance, link)
        # <<< clearance hook
        far = math.nan
        if wa is not None:
            _, pts = self._tcp_path(plan.q_start, plan.q_goal)
            dist = [wa.distance(p) for p in pts]
            far = max(dist)
            # a tool already outside may come back in, but never go further out
            if far > max(wa.radius_m, dist[0]) + 1e-4:
                problems.append(f"the tool would pass {far * 100:.1f} cm from the work-area centre on the way, outside "
                                f"its {wa.radius_m * 100:.0f} cm sphere")
        duration = float(d.max() * STEPS_PER_RAD / self.speed) if self.speed else math.inf
        return Check(plan, not problems, problems, dmax, j + 1, duration, clearance, link, self.speed, far)

    # -- motion ------------------------------------------------------------------------------

    def move_to(self, T: np.ndarray, gripper: float | None = None, *, label: str = "") -> dict:
        """Plan, check, confirm (real arm), execute with the E-stop armed. Returns a result dict."""
        return self._run_plan(self.arm.plan(T, gripper), label)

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

    def _run_plan(self, plan: Plan, label: str = "") -> dict:
        if s := self._stopped():
            return s
        c = self.check(plan)
        self.out(("[SIM] " if not self.real else "[REAL] ") + (f"{label}: " if label else "") + c.describe())
        path = self._record(plan, c, label)
        if not c.ok:
            return {"ok": False, "status": "blocked", "problems": c.problems}
        if bad := self.health():
            self._set_status(path, "motor_fault", problems=bad)
            return self._fault(bad, "before this move")
        if self.real and not self.auto:
            self._set_status(path, "waiting_for_go")
            ans = self.confirm("Type 'go' to move the REAL arm (anything else cancels): ").strip().lower()
            if ans != "go":
                self._set_status(path, "cancelled")
                return {"ok": False, "status": "cancelled"}
        self._set_status(path, "moving")
        motion = self._run_with_estop(lambda: self.arm.execute(plan, self.speed))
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

    def move_to_joints(self, q7, *, label: str = "") -> dict:
        """Go to a joint configuration (arm joints 1-7, rad): its tool pose by FK, solved seeded there,
        and refused if the solution is not that configuration (within 3 deg)."""
        q = self.arm.state().q.copy()
        q[:7] = q7
        T = self.model.tcp(q)
        plan = self.arm.http.solve(T, None, self.arm.state().q, seed=q)[0] if hasattr(self.arm, "http") else self.arm.plan(T)
        if plan.ok and np.degrees(np.abs(plan.q_goal[:7] - q[:7]).max()) > 3.0:
            plan.ok, plan.reason = False, "IK did not return the requested joint configuration"
        return self._run_plan(plan, label)

    # -- blended (continuous) motion through joint waypoints ---------------------------------------------

    def run_blended(self, qs, *, labels: list[str] | None = None, label: str = "", speed=None,
                    accel: int = 10, blend_at: float = 0.85, grippers: list | None = None, sync: bool = True) -> dict:
        """ONE continuous motion through joint waypoints (arm joints 1-7, rad), e.g. the goals the twin reached.

        Every segment is checked here first exactly like a single move (limits, table, meshes, work area, joint
        change; the first from the arm's present joints, each next from the previous waypoint), and nothing moves
        unless all pass; one confirmation for the whole motion. Then each goal goes to POST /goals (every joint
        gets its own servo speed so all arrive together on the straight joint line, the path checked here)
        without waiting, and the next one when the lead joint is `blend_at` of the way: no stop in between.
        Only the last goal waits for arrival. HOLD on SPACE/Ctrl+C, Stop, a motor fault, a refused goal, or a
        joint that stops making progress. speed: lead-joint steps/s, one for all or one per waypoint.
        grippers: per waypoint a jaw opening (0..1) to reach on the way there, or None (the gripper not written)."""
        if s := self._stopped():
            return s
        qs = [np.asarray(q, float)[:7] for q in qs]
        speeds = [self.speed if v is None else int(v) for v in (speed if isinstance(speed, (list, tuple)) else [speed] * len(qs))]
        grippers = list(grippers) if grippers is not None else [None] * len(qs)
        if not qs:
            return {"ok": True, "status": "already there"}
        q = np.asarray(self.arm.state().q, float).copy()
        paths, checks = [], []
        for k, q7 in enumerate(qs):
            q1 = q.copy()
            q1[:7] = q7
            if grippers[k] is not None:  # the jaws checked at the opening they move to
                q1[7] = (1 - float(grippers[k])) * 2.2026
            plan = Plan(self.model.tcp(q1), q.copy(), q1, grippers[k], True, "", {})
            c = self.check(plan)
            name = labels[k] if labels and k < len(labels) else f"{label} ({k + 1}/{len(qs)})"
            self.out(("[SIM] " if not self.real else "[REAL] ") + f"{name} [blended {k + 1}/{len(qs)}]: " + c.describe())
            paths.append(self._record(plan, c, name))
            checks.append(c)
            if not c.ok:
                return {"ok": False, "status": "blocked", "problems": c.problems, "check": c}
            q = q1
        if bad := self.health():
            return self._fault(bad, "before this motion")
        if self.real and not self.auto:
            for p in paths:
                self._set_status(p, "waiting_for_go")
            if self.confirm(f"Type 'go' to move the REAL arm through {len(qs)} blended waypoints: ").strip().lower() != "go":
                for p in paths:
                    self._set_status(p, "cancelled")
                return {"ok": False, "status": "cancelled"}
        for p in paths:
            self._set_status(p, "moving")
        self._blend_sync = sync
        motion = self._run_with_estop(lambda: self._blend(qs, speeds, accel, blend_at, grippers))
        st = motion.get("status")
        if bad := self._after_motion(motion):
            for p in paths:
                self._set_status(p, "motor_fault", problems=bad, motion=motion)
            return {**self._fault(bad, f"after this motion ({st})"), "motion": motion, "check": checks[-1]}
        for p in paths:
            self._set_status(p, str(st), motion=motion)
        return {"ok": st == "reached", "status": st, "motion": motion, "check": checks[-1]}

    def _blend(self, qs: list[np.ndarray], speeds: list[int], accel: int, blend_at: float, grippers: list) -> dict:
        """The sending loop of run_blended (runs in _run_with_estop's worker thread on the real arm)."""
        try:
            return self._blend_loop(qs, speeds, accel, blend_at, grippers)
        except Exception as e:  # the API or the station went away mid-motion: never leave the arm driving unwatched
            self._halt(f"error: {e}")
            return {"status": "error", "detail": str(e)}

    def _blend_loop(self, qs: list[np.ndarray], speeds: list[int], accel: int, blend_at: float, grippers: list) -> dict:
        arm = self.arm
        q_prev = np.asarray(arm.state().q[:7], float)
        t_start = time.monotonic()
        ticket = None
        for k, q7 in enumerate(qs):
            if self.halted or self.stopped:
                return self._held_again(k)
            last = k == len(qs) - 1
            speed = speeds[k]
            # after_ticket: if a HOLD (watchdog, operator) or any other command took the arm since the previous goal,
            # the API refuses this one (409) and the loop holds: a HOLD is never overridden by the rest of the blend
            kw = {} if getattr(self, "_blend_sync", True) else {"sync": False}
            r = arm.send_goals(q7, speed, accel, wait=last, after_ticket=ticket, gripper=grippers[k], **kw)
            ticket = r.get("ticket", ticket)
            m = dict(r.get("motion") or {})
            if last:
                return {**m, "blended": len(qs), "total_ms": int((time.monotonic() - t_start) * 1000)}
            if m.get("status") != "sent":
                self._halt(f"waypoint {k + 1}: {m.get('status')} {r.get('detail', '')}")
                return {**m, "status": m.get("status") or "refused", "detail": r.get("detail"), "at": k}
            d = q7 - q_prev
            lead = int(np.argmax(np.abs(d)))
            if arm.simulated or abs(d[lead]) < math.radians(0.3):
                q_prev = q7
                continue
            expect = float(r.get("duration_s") or abs(d[lead]) * STEPS_PER_RAD / max(1, speed))
            if abs(d[lead]) < math.radians(3.0):  # a small step (e.g. 1 of 10 in a straight lift): the ~1 deg P-only sag
                # is the same size as the step, so progress reads negative (tea bag lift held at -49 %, 2026-12-06):
                # give it its time instead of judging progress
                time.sleep(min(max(expect, 0.05), 1.0))
                q_prev = q7
                continue
            t0 = time.monotonic()
            bad_polls = 0
            while True:
                if self.halted or self.stopped:
                    return self._held_again(k)
                s = arm.state()
                bad = health_problems(s, expect_torque=True)
                # the far servos report isolated voltage/temperature outliers (motion log 03:05): a problem must
                # show on 3 polls in a row, as the watchdog's rules need 3 consecutive samples
                bad_polls = bad_polls + 1 if bad else 0
                if bad_polls >= 3:
                    self._halt("; ".join(bad))
                    return {"status": "motor_fault", "problems": bad, "at": k}
                prog = float((s.q[lead] - q_prev[lead]) / d[lead])
                waited = time.monotonic() - t0
                if prog >= blend_at:
                    break
                if waited >= 1.5 * expect + 0.5:
                    if prog >= 0.5:  # load sag: the lead stopped short of blend_at, but it got there
                        break
                    why = f"joint {lead + 1} only {prog * 100:.0f} % of the way to waypoint {k + 1} after {waited:.1f} s"
                    self._halt(why)
                    return {"status": "stalled", "detail": why, "at": k}
                time.sleep(0.02)
            q_prev = q7
        return {"status": "reached"}

    def _held_again(self, k: int) -> dict:
        """Stopped from outside (SPACE/Ctrl+C/Stop) while a goal may have been in flight: HOLD once more, so a goal
        that reached the API after the first HOLD is overwritten too."""
        if self.real:
            try:
                self.arm.hold()
            except Exception as e:
                self.out(f"  HOLD FAILED: {e}")
        return {"status": "held", "at": k}

    def _halt(self, why: str) -> None:
        """HOLD the real arm (goals := present, torque stays on) and send nothing more."""
        self.halted = True
        if self.real:
            try:
                self.out(f"  HOLD ({why}): {self.arm.hold()}")
            except Exception as e:
                self.out(f"  HOLD FAILED ({why}): {e}")

    def gripper(self, open_: float, max_load_pct: float | None = None) -> dict:
        if not 0.0 <= open_ <= 1.0:
            return {"ok": False, "status": "blocked", "problems": ["gripper must be 0..1"]}
        if s := self._stopped():
            return s
        if bad := self.health():
            return self._fault(bad, "before moving the gripper")
        if self.real and not self.auto:
            if self.confirm(f"Type 'go' to set the REAL gripper to {open_:.2f}: ").strip().lower() != "go":
                return {"ok": False, "status": "cancelled"}
        motion = self._run_with_estop(lambda: self.arm.set_gripper(open_, self.speed, max_load_pct))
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
        self.halted = False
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
                        held = self.halted = True
                        self.out("  HOLD sent: " + str(self.arm.hold()))
                        self.out("  press 't' to release torque (the arm WILL drop), anything else to keep holding")
                    elif ch == "t" and held:
                        self.out("  torque OFF: " + str(self.arm.set_torque(False)))
                        released, self.driven = True, False  # limp on purpose: not a fault
                else:
                    t.join(0.05)
        except KeyboardInterrupt:
            self.halted = True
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
