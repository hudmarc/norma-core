"""ArmService: preconditions, IK solving, and motion execution for one request."""
from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import numpy as np

from elrobot_ik.calibration.mapper import MotorMapper, clamp_to_arc, step_distance
from elrobot_ik.config import ACCEL_RANGE, SPEED_RANGE, Settings, clamp
from elrobot_ik.kinematics.ik import IKResult, IKSolver
from elrobot_ik.kinematics.model import ElrobotModel
from elrobot_ik.kinematics.transforms import rotation_to_rpy
from elrobot_ik.station.arms import ELROBOT_MOTOR_IDS, BusSnapshot, find_arm, role
from elrobot_ik.station.cameras import (
    FF_JPEG,
    FF_VP8,
    INFERENCE_STATES_QUEUE,
    MAX_CHAIN,
    CameraEntry,
    CameraFrame,
    CameraQueue,
    decode_vp8_chain,
    entry_id,
    entry_id_bytes,
    parse_camera_entry,
    parse_camera_queues,
)
from elrobot_ik.motion_profile import accel_steps_s2, trapezoid_duration
from elrobot_ik.motion_monitor import parse_samples
from elrobot_ik.station.client import StationError
from elrobot_ik.station.proto import mirroring_pb2
from elrobot_ik.station.commands import (
    accel_command,
    accels_command,
    drive_commands,
    goal_command,
    mirroring_stop_command,
    speeds_command,
    torque_command,
    torque_limit_command,
    speed_map_command,
    accel_map_command,
    speed_command,
)

log = logging.getLogger(__name__)

PATH_CHECK_MAX_STEPS = 10
PATH_CHECK_STEP_RAD = math.radians(5)  # one collision check per 5 deg of the largest joint move
ARC_MISMATCH_WARN_DEG = 10.0
LIMIT_EPS_RAD = 1e-4
CAMERA_LIST_TTL_S = 3.0
GRIPPER_MOTOR = 8
MIRRORING_QUEUE = "inference/mirroring"
IN_FLIGHT_SPEED_STEPS_S = 50  # present speed at/above this = still moving (the servo reports it in ~50 steps/s units)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, detail: str, **extra):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.extra = extra


@dataclass
class MotionResult:
    status: str  # reached | stalled | timeout | unknown | not_executed
    # reached: every commanded motor within tolerance of its goal.
    # stalled: the servos stopped moving outside tolerance. Small residuals (load sag) are
    #          re-commanded first; a motor far short (blocked, or jaws on an object) is not pushed
    #          on: its goal is pulled back to where it stopped (the gripper keeps a bounded squeeze).
    # timeout: still moving when the per-attempt deadline passed.
    # unknown: the goal was written but the service stopped watching before arrival could be
    #          confirmed: the station disconnected, stopped publishing state, lost the arm's bus,
    #          or a newer command for this arm took over (its goals replace these).
    # not_executed: nothing was written: a dry run, or a newer command for this arm arrived
    #          while this one was still waiting for the arm.
    duration_ms: int = 0

    def public(self) -> dict:
        return {"status": self.status, "duration_ms": self.duration_ms}


NOT_EXECUTED = MotionResult("not_executed")


@dataclass
class SolveOutcome:
    joint_angles_rad: list[float]
    motor_steps: list[int]  # empty for a dry run on an uncalibrated arm
    tcp_pose: np.ndarray
    motion: MotionResult

    @property
    def executed(self) -> bool:
        return self.motion.status != "not_executed"


def pose_dict(T: np.ndarray) -> dict:
    R = T[:3, :3]
    roll, pitch, yaw = rotation_to_rpy(R)
    return {
        "position": {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3])},
        "rpy": {"roll": roll, "pitch": pitch, "yaw": yaw},
        # Direction the jaws open in (gripper X axis) about the vertical: 0 = along world X (forward),
        # positive = counter-clockwise seen from above.
        "rotation_deg": math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))),
    }


class ArmService:
    def __init__(self, client, model: ElrobotModel, solver: IKSolver, mapper: MotorMapper, settings: Settings):
        self.client = client
        self.model = model
        self.solver = solver
        self.mapper = mapper
        self.settings = settings
        self._warned_arcs: set[tuple[str, int]] = set()
        self._arm_locks: dict[str, asyncio.Lock] = {}
        self._tickets: dict[str, int] = {}  # per arm: the ticket of the newest motion/torque request
        self._camera_cache: tuple[float, list[CameraQueue]] | None = None
        # The placo model is one mutable object: solves run in a worker thread under this lock
        # (so the event loop keeps serving the station link), and the loop-side fk waits for them.
        self._model_lock = asyncio.Lock()
        # Motion timing: tests run the executor on a simulated station's virtual clock (tests/sim.py attach()).
        self._clock: Callable[[], float] = time.monotonic
        self._sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

    @classmethod
    def build(cls, client, settings: Settings, model: ElrobotModel | None = None) -> ArmService:
        """Production wiring: one model, its solver and the step mapper."""
        model = model or ElrobotModel()
        mapper = MotorMapper(model.joint_limits)
        return cls(client, model, IKSolver(model), mapper, settings)

    # -- station errors and freshness --------------------------------------

    @staticmethod
    def _station_error(e: StationError) -> ServiceError:
        if e.code == "not_found":
            return ServiceError(404, "not_found", e.detail)
        return ServiceError(503, f"station_{e.code}", e.detail)

    def _fresh_buses(self) -> list[BusSnapshot]:
        if not self.client.connected:
            raise ServiceError(503, "station_disconnected", f"station {self.settings.station_url} not connected")
        age = self.client.frame_age_ms()
        if age is None:
            raise ServiceError(503, "no_frame", "no motor state received from station yet")
        if age > self.settings.stale_after_ms:
            raise ServiceError(503, "stale_frame", f"latest motor state is {age:.0f} ms old", age_ms=age)
        return self.client.buses()

    def resolve(self, arm_id: str) -> BusSnapshot:
        buses = self._fresh_buses()
        bus = find_arm(buses, arm_id)
        if bus is None:
            raise ServiceError(404, "not_found", f"arm '{arm_id}' not on station", candidates=[b.serial for b in buses if b.is_elrobot])
        return bus

    # -- read-only views -----------------------------------------------------

    def health(self) -> dict:
        return {
            "status": "ok" if self.client.connected else "degraded",
            "station_url": self.settings.station_url,
            "station_connected": bool(self.client.connected),
            "last_frame_age_ms": self.client.frame_age_ms(),
        }

    async def list_arms(self) -> list[dict]:
        """Every ElRobot arm the station sees: role, calibration, torque, joints and tool point pose."""
        buses = self._fresh_buses()
        async with self._model_lock:
            return [self._arm(b) for b in buses if b.is_elrobot]

    def _arm(self, bus: BusSnapshot) -> dict:
        calibrated = self.mapper.is_calibrated(bus)
        angles = self._current_angles(bus) if calibrated else None
        return {
            "id": bus.serial,
            "role": role(bus),
            "calibrated": calibrated,
            "torque_enabled": all(m.torque_enabled for m in bus.motors),
            "pose": pose_dict(self.model.fk(angles)) if calibrated else None,
            "gripper": self._gripper_fraction(angles[7]) if calibrated else None,
            "joints": [
                {"motor": motor_id, "angle_rad": angles[i] if calibrated else None, "steps": bus.motor(motor_id).steps,
                 "torque_enabled": bus.motor(motor_id).torque_enabled, "voltage_v": round(bus.motor(motor_id).voltage_v, 1),
                 "error": bus.motor(motor_id).error_detail or None}
                for i, motor_id in enumerate(ELROBOT_MOTOR_IDS)
            ],
        }

    # -- calibration preconditions ----------------------------------------------

    def _require_calibrated(self, bus: BusSnapshot) -> None:
        uncal = self.mapper.uncalibrated_motors(bus)
        if uncal:
            raise ServiceError(409, "not_calibrated", f"arm {bus.serial} is not calibrated", motors=uncal)

    def _require_movable(self, bus: BusSnapshot) -> None:
        """Calibrated and no motor reporting an error: the preconditions of every motion."""
        self._require_calibrated(bus)
        errored = [m for m in bus.motors if m.error]
        if errored:
            raise ServiceError(409, "motor_error", "motors report error flags",
                               motors=[m.id for m in errored], details={m.id: m.error_detail for m in errored})

    def _current_angles(self, bus: BusSnapshot) -> list[float]:
        self._require_calibrated(bus)
        for i, motor_id in enumerate(ELROBOT_MOTOR_IDS):
            mismatch = self.mapper.arc_mismatch_deg(i, bus.motor(motor_id))
            key = (bus.serial, motor_id)
            if abs(mismatch) > ARC_MISMATCH_WARN_DEG and key not in self._warned_arcs:
                self._warned_arcs.add(key)
                log.warning("arm %s motor %d: calibrated arc differs from URDF range by %.1f deg", bus.serial, motor_id, mismatch)
        return self.mapper.bus_angles(bus)

    # -- gripper -----------------------------------------------------------------

    def _gripper_fraction(self, angle: float) -> float:
        """0 = closed (URDF upper limit), 1 = open (URDF 0 rad)."""
        lim = self.mapper.limits[7]
        return min(1.0, max(0.0, (lim.upper - angle) / lim.span))

    def _gripper_angle(self, fraction: float) -> float:
        """The single validator of the 0..1 gripper rule, for every transport."""
        if not 0.0 <= fraction <= 1.0:
            raise ServiceError(422, "invalid_gripper", "gripper opening must be between 0 (closed) and 1 (open)")
        lim = self.mapper.limits[7]
        return lim.upper - fraction * lim.span

    # -- cameras ---------------------------------------------------------------------

    async def _camera_queues(self, *, refresh: bool = False) -> list[CameraQueue]:
        now = time.monotonic()
        if not refresh and self._camera_cache and now - self._camera_cache[0] < CAMERA_LIST_TTL_S:
            return self._camera_cache[1]
        try:
            entries = await self.client.read_tail(INFERENCE_STATES_QUEUE, 1)
        except StationError as e:
            raise self._station_error(e) from e
        cams = parse_camera_queues(entries[-1][1]) if entries else []
        self._camera_cache = (now, cams)
        return cams

    async def _latest_entry(self, queue: str) -> tuple[bytes, CameraEntry] | None:
        """The newest frame entry of a camera queue as (entry id, entry), or None when its recent entries hold no frame."""
        for n in (1, 3):  # the newest entry is almost always a frame; look further only for device events
            try:
                entries = await self.client.read_tail(queue, n)
            except StationError as e:
                if e.code == "not_found":
                    return None
                raise self._station_error(e) from e
            for id_, data in reversed(entries):
                if (entry := self._parse_entry(data)) is not None:
                    return id_, entry
            if len(entries) < n:
                return None
        return None

    @staticmethod
    def _parse_entry(data: bytes) -> CameraEntry | None:
        try:
            return parse_camera_entry(data)
        except ValueError as e:
            raise ServiceError(415, "unsupported_codec", str(e)) from e

    async def _latest_frame(self, queue: str) -> CameraFrame | None:
        """The newest frame of a camera queue as a JPEG, decoding a VP8 chain when the station stores VP8."""
        latest = await self._latest_entry(queue)
        if latest is None:
            return None
        id_, entry = latest
        if entry.kind == FF_JPEG:
            jpeg, width, height = entry.data, entry.width, entry.height
        else:
            jpeg, width, height = await self._decode_vp8(queue, id_, entry)
        return CameraFrame(jpeg, width, height, entry.camera_name, entry.camera_unique_id, entry.stamp_ns)

    async def _decode_vp8(self, queue: str, id_: bytes, entry: CameraEntry) -> tuple[bytes, int, int]:
        """Read the VP8 chain from its keyframe entry to `id_` and decode it to the picture at `id_`."""
        keyframe = entry.keyframe_id(id_)
        last = entry_id(id_)
        if keyframe is None or keyframe > last or last - keyframe >= MAX_CHAIN:
            raise ServiceError(503, "no_frame", f"camera frame {last} names no usable keyframe (chain start {keyframe})")
        try:
            chain = await self.client.read_from(queue, entry_id_bytes(keyframe), last - keyframe + 1)
        except StationError as e:
            raise self._station_error(e) from e
        packets = []
        expected = keyframe
        for raw_id, data in chain:
            if entry_id(raw_id) != expected:
                raise ServiceError(503, "no_frame", f"camera chain {keyframe}..{last} has a gap at entry {expected}")
            expected += 1
            member = self._parse_entry(data)
            if member is None:
                continue  # a device event inside the chain carries no frame
            if member.kind != FF_VP8 or member.keyframe_id(raw_id) != keyframe:
                raise ServiceError(503, "no_frame", f"camera chain {keyframe}..{last} holds a frame of another chain at entry {expected - 1}")
            packets.append(member.data)
        if expected != last + 1:
            raise ServiceError(503, "no_frame", f"camera chain {keyframe}..{last} is not fully stored yet")
        try:
            return await asyncio.to_thread(decode_vp8_chain, packets)
        except ValueError as e:
            raise ServiceError(503, "no_frame", str(e)) from e

    async def list_cameras(self) -> list[dict]:
        """Cameras the station is streaming, with the id to use in `camera_image`."""
        queues = await self._camera_queues()
        latest = await asyncio.gather(*(self._latest_entry(cq.queue) for cq in queues))
        frames = [e for _, e in (x or (None, None) for x in latest)]
        return [
            {"id": cq.id, "name": f.camera_name if f else "", "unique_id": f.camera_unique_id if f else "",
             "width": f.width if f else 0, "height": f.height if f else 0}
            for cq, f in zip(queues, frames)
        ]

    async def camera_image(self, camera_id: str) -> tuple[bytes, dict]:
        """(JPEG bytes, metadata) of the latest frame from one camera."""
        cams = await self._camera_queues()
        match = next((c for c in cams if c.id == camera_id), None)
        if match is None:  # a camera may have appeared since the cached listing: look again before refusing
            cams = await self._camera_queues(refresh=True)
            match = next((c for c in cams if c.id == camera_id), None)
        if match is None:
            raise ServiceError(404, "not_found", f"camera '{camera_id}' not on station", candidates=[c.id for c in cams])
        frame = await self._latest_frame(match.queue)
        if frame is None:
            raise ServiceError(503, "no_frame", f"camera '{camera_id}' has not published a frame yet")
        return frame.jpeg, {"id": camera_id, "name": frame.camera_name, "unique_id": frame.camera_unique_id,
                            "width": frame.width, "height": frame.height, "stamp_ns": frame.stamp_ns}

    # -- motion --------------------------------------------------------------------

    async def move_to(self, arm_id, T_world_tcp, *, gripper, execute, speed, accel, seed=None, nearest=False) -> SolveOutcome:
        """`seed` (8 angles) replaces the arm's present joints as the IK start, and, for a solve-only
        request, as the start of the path check (planning a later waypoint). An execute always checks
        the path from the present joints. `nearest` picks the solution closest to the seed."""
        T = np.asarray(T_world_tcp, dtype=float)
        return await self._solve(arm_id, lambda s: self.solver.solve_pose(T, s, accept=self._collision_free, nearest=nearest),
                                 gripper=gripper, execute=execute, speed=speed, accel=accel, seed_override=seed)

    async def set_gripper(self, arm_id: str, open_fraction: float, *, speed, accel, max_load_pct=None) -> dict:
        """Open (1.0) or close (0.0) the jaws without moving the arm."""
        angle = self._gripper_angle(open_fraction)
        bus = self.resolve(arm_id)
        self._require_movable(bus)
        steps = self.mapper.angle_to_steps(7, angle, bus.motor(8))
        async with self._exclusive(bus.serial) as ticket:
            limit = None if max_load_pct is None else int(round(float(max_load_pct) * 10))
            motion = await self._execute(bus, {8: steps}, speed, accel, ticket, gripper_limit=limit)
        return {"id": bus.serial, "gripper": open_fraction, "motion": motion.public()}

    async def set_torque(self, arm_id: str, enabled: bool) -> dict:
        bus = self.resolve(arm_id)
        async with self._exclusive(bus.serial):
            if enabled:
                await self._release_mirroring(bus)  # the leader must not fight the hold
            await self._send([torque_command(bus.serial, ELROBOT_MOTOR_IDS, enabled)])
        return {"id": bus.serial, "torque_enabled": enabled}

    async def hold(self, arm_id: str) -> dict:
        """Stop every motor where it is now: its goal becomes its present position.

        Torque stays as it is, so a held arm does not drop. Takes the newest ticket, so a motion in
        flight stops being watched (it reports `unknown`); its old goals are overwritten here.
        """
        bus = self.resolve(arm_id)
        async with self._exclusive(bus.serial):
            now = self.resolve(arm_id)  # the freshest snapshot, taken after any queued request
            # A failed read is published with empty/short data, which decodes as position 0: holding there would
            # drive the joint toward 0. Hold only motors with a full, error-free snapshot (others are left alone).
            # A protection flag (overload, overheat...) comes with a FULL snapshot: its position is valid and the motor
            # must be held too, or it keeps driving at its old goal and moves when the protection lets go (2026-12-06:
            # J2 in overload was skipped, kept its 'look' goal and swung up ~69 deg when its protection cap was raised).
            goals = {m.id: m.steps for m in now.motors if m.id in ELROBOT_MOTOR_IDS
                     and (not m.error_detail or m.error_detail.startswith("status register"))}
            await self._release_mirroring(bus)
            await self._send([goal_command(bus.serial, goals)])
        return {"id": bus.serial, "held": True, "goal_steps": [goals.get(i, -1) for i in ELROBOT_MOTOR_IDS]}

    async def drive_joints(self, arm_id: str, angles: list[float], *, speed, accel, wait: bool,
                           after_ticket: int | None = None, gripper: float | None = None, sync: bool = True) -> dict:
        """Joint goals for motors 1-7 (rad), synchronized: each joint's servo speed is the request's `speed` scaled
        by its distance to go over the lead joint's (from where the joints ARE: at a blend point they still owe the
        rest of the previous segment), so all arrive together on the straight joint line; every joint gets the
        request's `accel` (a lower one on a still-moving joint would let it overshoot the new goal). No IK.
        Checked: joint limits, collision at the goal and along the line from the present joints.
        `wait=False` returns as soon as the goals are written (status `sent`) for the caller to blend the next goal
        in; `wait=True` waits for arrival like move-to. `after_ticket`: the `ticket` of the previous /goals call of
        the same blended motion; if any other command (HOLD, a move, the gripper, torque) took the arm since, the
        goals are refused (409 superseded): a HOLD is never overridden by the rest of a blend. `gripper` (0..1):
        the jaws move to that opening during this segment (torque-capped like any gripper move); omitted, the
        gripper is not written at all (a squeeze on a held object survives). `sync=False`: every joint at `speed`
        (the equal-speed executor's path: short moves finish first), e.g. if synchronized speeds look wobbly."""
        if len(angles) not in (7, 8):
            raise ServiceError(422, "invalid_request", "joints_rad needs 7 angles (motors 1-7)")
        bus = self.resolve(arm_id)
        self._require_movable(bus)
        present = self._current_angles(bus)
        target = [float(a) for a in angles[:7]] + [present[7] if gripper is None else self._gripper_angle(gripper)]
        async with self._model_lock:
            await asyncio.to_thread(self._validate_joints, target, present)
        ids = ELROBOT_MOTOR_IDS[:7] if gripper is None else ELROBOT_MOTOR_IDS
        goals = {i: self.mapper.angle_to_steps(k, target[k], bus.motor(i)) for k, i in enumerate(ids)}
        speed = clamp(self.settings.motion_speed if speed is None else int(speed), *SPEED_RANGE)
        accel = clamp(self.settings.motion_accel if accel is None else int(accel), *ACCEL_RANGE)
        accel = max(1, min(accel, self.settings.max_accel))
        dist = {i: step_distance(goals[i], bus.motor(i).steps) for i in ids}
        lead = max(d for i, d in dist.items() if i != GRIPPER_MOTOR)  # the gripper follows the arm's timing
        speeds = {i: int(clamp(math.ceil(speed * dist[i] / lead) if lead and sync else speed, self.settings.sync_min_speed, speed))
                  for i in ids}
        accels = {i: accel for i in ids}
        duration = trapezoid_duration(lead, speed, accel_steps_s2(accel))
        if after_ticket is not None and self._tickets.get(bus.serial, 0) != int(after_ticket):
            raise ServiceError(409, "superseded", "another command (HOLD, a move, the gripper or torque) took the arm "
                               "since the previous goals of this motion: not continuing it",
                               ticket=self._tickets.get(bus.serial, 0))
        async with self._exclusive(bus.serial) as ticket:
            motion = await self._drive_sync(bus, goals, speeds, accels, ticket, wait)
        return {"id": bus.serial, "ticket": ticket, "goal_steps": [goals[i] for i in ids],
                "speeds": [speeds[i] for i in ids], "accels": [accels[i] for i in ids],
                "duration_s": round(duration, 3), "motion": motion.public()}

    def _validate_joints(self, target: list[float], start: list[float]) -> None:
        violations = [(lim.name, a) for a, lim in zip(target[:7], self.mapper.limits[:7])
                      if a < lim.lower - LIMIT_EPS_RAD or a > lim.upper + LIMIT_EPS_RAD]
        if violations:
            raise ServiceError(422, "limit_violation", "joint goals outside the joint limits", joints=violations)
        at_target = self.model.collisions(target)
        if at_target.any:
            raise ServiceError(422, "collision", "the joint goals collide with the robot or the table",
                               self_pairs=at_target.self_pairs, table_pairs=at_target.table_pairs)
        self_pairs, table_pairs = self._check_path(start, target)
        if self_pairs or table_pairs:
            raise ServiceError(422, "collision", "the path to the joint goals collides with the robot or the table",
                               self_pairs=self_pairs, table_pairs=table_pairs)

    async def _drive_sync(self, bus: BusSnapshot, goals: dict[int, int], speeds: dict[int, int], accels: dict[int, int],
                          ticket: int, wait: bool) -> MotionResult:
        """Per-motor speed/accel, then the goals. Operator rules kept: a limp motor is first held in place
        (goal := present energizes it), and after a torque-on every motor must read torque ON before a
        target is sent. When every motor already holds torque, no torque-on is sent (nothing to read back
        beyond the fresh snapshot, which shows all of them on): a blended goal costs no 80 ms wait."""
        if self._superseded(bus.serial, ticket):
            return NOT_EXECUTED
        t0 = self._clock()
        await self._release_mirroring(bus)
        fresh = self.resolve(bus.serial)
        self._require_movable(fresh)
        limp = {m.id: m.steps for m in fresh.motors if m.id in ELROBOT_MOTOR_IDS and not m.torque_enabled and not m.error_detail}
        setup = [speeds_command(bus.serial, speeds), accels_command(bus.serial, accels)]
        if GRIPPER_MOTOR in goals:
            setup.append(torque_limit_command(bus.serial, [GRIPPER_MOTOR], self.settings.gripper_torque_limit))
        if limp:
            await self._send([goal_command(bus.serial, limp)])
            await self._send([torque_command(bus.serial, list(goals), True), *setup])
            await self._sleep(0.08)
            off = [m.id for m in self.resolve(bus.serial).motors if m.id in ELROBOT_MOTOR_IDS and not m.torque_enabled]
            if off:
                log.warning("arm %s: torque readback: motors %s read torque OFF after torque-on; no target sent", bus.serial, off)
                return MotionResult("stalled", int((self._clock() - t0) * 1000))
        else:
            await self._send(setup)
        goal = goal_command(bus.serial, goals)
        if not wait:
            await self._send([goal])
            return MotionResult("sent", int((self._clock() - t0) * 1000))
        return await self._arrive(fresh, goals, goal, ticket, t0, max(speeds.values()), max(accels.values()))

    # -- motion internals ----------------------------------------------------------

    def _collision_free(self, angles: list[float]) -> bool:
        """IK restart filter: reject solutions that collide at the target itself."""
        return not self.model.collisions(angles).any

    @asynccontextmanager
    async def _exclusive(self, serial: str) -> AsyncIterator[int]:
        """Serialize motion and torque requests per arm; the newest request wins.

        Every request takes a ticket. A motion in flight stops waiting as soon as a newer ticket
        exists (it reports `unknown`: the service no longer watches it), and a queued request whose
        ticket is already stale returns `not_executed` without driving the arm, so only the latest
        goals are written.
        """
        lock = self._arm_locks.setdefault(serial, asyncio.Lock())
        self._tickets[serial] = ticket = self._tickets.get(serial, 0) + 1
        async with lock:
            yield ticket

    def _superseded(self, serial: str, ticket: int) -> bool:
        return self._tickets.get(serial) != ticket

    def _seed(self, bus: BusSnapshot, gripper: float | None, calibrated: bool) -> list[float]:
        # Uncalibrated arms can still get a dry-run solve from the home pose.
        seed = self._current_angles(bus) if calibrated else [0.0] * 7 + [self.mapper.limits[7].lower]
        if gripper is not None:
            seed[7] = self._gripper_angle(gripper)
        return seed

    async def _solve(self, arm_id: str, solve: Callable[[list[float]], IKResult], *, gripper, execute, speed, accel,
                     seed_override=None) -> SolveOutcome:
        bus = self.resolve(arm_id)
        calibrated = self.mapper.is_calibrated(bus)
        present = self._seed(bus, gripper, calibrated)
        seed = present
        if seed_override is not None:
            seed = [float(a) for a in seed_override]
            if gripper is not None:
                seed[7] = present[7]  # the requested opening, as _seed set it
        path_start = present if execute else seed
        async with self._model_lock:
            res, tcp_pose = await asyncio.to_thread(self._solve_and_check, solve, seed, calibrated, path_start)
        motor_steps = self.mapper.angles_to_steps(res.angles, bus) if calibrated else []
        outcome = SolveOutcome(list(res.angles), motor_steps, tcp_pose, NOT_EXECUTED)
        if not execute:
            return outcome
        self._require_movable(bus)
        goals = dict(zip(ELROBOT_MOTOR_IDS, motor_steps))
        if gripper is None:
            # "Omitted keeps the current opening": leave the gripper servo's goal alone. Re-writing its
            # present position as the goal would cancel the squeeze on anything the jaws are holding.
            del goals[8]
        async with self._exclusive(bus.serial) as ticket:
            outcome.motion = await self._execute(bus, goals, speed, accel, ticket)
        return outcome

    def _solve_and_check(self, solve: Callable[[list[float]], IKResult], seed: list[float], calibrated: bool,
                         path_start: list[float] | None = None) -> tuple[IKResult, np.ndarray]:
        """The CPU-bound part of a request (IK restarts plus collision checks), run off the event loop."""
        res = solve(seed)
        if not res.reachable:
            raise ServiceError(422, "unreachable", "target is out of reach or violates joint limits",
                               position_error=res.position_error, angle_error=res.angle_error)
        start = seed if path_start is None else path_start
        self._validate_solution(res, start=start if calibrated else res.angles)
        return res, self.model.fk(res.angles)

    def _validate_solution(self, res: IKResult, start: list[float]) -> None:
        """Limits (belt and braces: the solver enforces them), collision at the target, then along the path."""
        violations = [(lim.name, a) for a, lim in zip(res.angles, self.mapper.limits)
                      if a < lim.lower - LIMIT_EPS_RAD or a > lim.upper + LIMIT_EPS_RAD]
        if violations:
            # A clamped goal would be a configuration the collision check never saw.
            raise ServiceError(500, "limit_violation", "solver returned angles outside joint limits", joints=violations)
        if not res.accepted:  # the solver's accept filter already cleared the target otherwise
            at_target = self.model.collisions(res.angles)
            if at_target.any:
                raise ServiceError(422, "collision", "solution collides with the robot or the table at the target",
                                   self_pairs=at_target.self_pairs, table_pairs=at_target.table_pairs)
        self_pairs, table_pairs = self._check_path(start, res.angles)
        if self_pairs or table_pairs:
            raise ServiceError(422, "collision", "the path to the target collides with the robot or the table",
                               self_pairs=self_pairs, table_pairs=table_pairs)

    def _check_path(self, start, target) -> tuple[list, list]:
        """Collision pairs that appear along the straight joint-space path, excluding pairs already
        in contact at the start pose: a resting arm often has touching brackets, and moving away from
        that is not a collision caused by the motion. Sampled every 5 deg of the largest joint move."""
        a, b = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
        at_start = self.model.collisions(list(a))
        known = {frozenset(p) for p in at_start.self_pairs + at_start.table_pairs}
        steps = int(clamp(math.ceil(float(np.max(np.abs(b - a))) / PATH_CHECK_STEP_RAD), 1, PATH_CHECK_MAX_STEPS))
        found: dict[str, list] = {"self": [], "table": []}
        for k in range(1, steps + 1):
            rep = self.model.collisions(list(a + (b - a) * (k / steps)))
            for kind, pairs in (("self", rep.self_pairs), ("table", rep.table_pairs)):
                found[kind].extend(p for p in pairs if frozenset(p) not in known and p not in found[kind])
        return found["self"], found["table"]

    async def _mirroring_active(self, serial: str) -> bool:
        """Is a station mirroring running with this bus as its source or one of its targets? From the station's own
        state (newest `inference/mirroring` entry); no queue/entry means mirroring never ran. An unreadable state
        refuses the motion (503) rather than guess either way."""
        read_tail = getattr(self.client, "read_tail", None)
        if read_tail is None:  # a client without queue access (test doubles) cannot be mirroring-aware
            return False
        try:
            entries = await read_tail(MIRRORING_QUEUE, 1)
        except StationError as e:
            if e.code == "not_found":
                return False
            raise self._station_error(e) from e
        if not entries:
            return False
        state = mirroring_pb2.RxEnvelope.FromString(entries[-1][1]).state
        return any(m.source.id.unique_id == serial or any(t.id.unique_id == serial for t in m.targets)
                   for m in state.mirroring)

    async def _release_mirroring(self, bus: BusSnapshot) -> None:
        """Stop mirroring for this bus only when it is actually active.

        The station's stop-mirror handler frees the bus: Torque(0) to EVERY motor, from an async task
        (drivers/motors-mirroring/src/inference/mod.rs, stop()), so that torque-off can land after our own torque-on
        and goals and leave the arm limp at the start of a move (logged 2026-12-06 03:42: mirroring cmd ->
        sync_write 0x28=0 to all 8 -> torque-on for the commanded motors only; the gripper stayed limp). When we do
        have to stop it, we wait until that torque-off has landed before anything energizes the arm again.
        """
        if not await self._mirroring_active(bus.serial):
            return
        await self._send([mirroring_stop_command(bus.serial)])
        deadline = self._clock() + self.settings.mirroring_release_s
        while self._clock() < deadline:
            await self._sleep(self.settings.poll_s)
            now = self.resolve(bus.serial)
            if not any(m.torque_enabled for m in now.motors):
                return
        raise ServiceError(503, "mirroring_release", "mirroring stopped, but the station's torque-off did not land within "
                           f"{self.settings.mirroring_release_s:.1f} s: not energizing (it could still switch our torque off)")

    def _in_flight(self, serial: str, goals: dict[int, int]) -> bool:
        """Is any of these motors still moving (present speed >= IN_FLIGHT_SPEED_STEPS_S)?"""
        samples = parse_samples(getattr(self.client, "latest_frame", None), serial) or {}
        return any(s.valid and abs(s.present_speed) >= IN_FLIGHT_SPEED_STEPS_S for i, s in samples.items() if i in goals)

    async def _send(self, commands) -> None:
        try:
            await self.client.send_commands(commands)
        except StationError as e:
            raise self._station_error(e) from e

    async def _execute(self, bus: BusSnapshot, goals: dict[int, int], speed, accel, ticket: int,
                       gripper_limit: int | None = None) -> MotionResult:
        """Drive the motors in `goals` (motor id -> steps); others are left alone."""
        if self._superseded(bus.serial, ticket):  # a newer command arrived while queued: never drive stale goals
            return NOT_EXECUTED
        speed = clamp(self.settings.motion_speed if speed is None else int(speed), *SPEED_RANGE)
        accel = clamp(self.settings.motion_accel if accel is None else int(accel), *ACCEL_RANGE)
        accel = max(1, min(accel, self.settings.max_accel))  # power: low accelerations keep the 4 A supply's peak down
        t0 = self._clock()
        # Release the bus from the station's leader->follower mirroring, or the leader's goals
        # would override ours while we move; then torque, speed and accel in one write.
        await self._release_mirroring(bus)
        # Operator rule: before every torque-on, target := present position (a goal write energizes the motor in place),
        # then torque is read back on all 8 motors before the first target is sent.
        fresh = self.resolve(bus.serial)
        limp = {m.id: m.steps for m in fresh.motors if m.id in ELROBOT_MOTOR_IDS and not m.torque_enabled and not m.error_detail}
        if limp:
            await self._send([goal_command(bus.serial, limp)])
        *setup, goal = drive_commands(bus.serial, goals, speed, accel)
        if self.settings.sync_joints:  # every arm joint gets speed and accel scaled to its distance: they start and
            # finish together (one straight joint-space motion, not one joint after another); the gripper keeps its own
            present = {m.id: m.steps for m in fresh.motors}
            dist = {i: step_distance(g, present[i]) for i, g in goals.items() if i != GRIPPER_MOTOR and present.get(i, -1) >= 0}
            dmax = max(dist.values(), default=0)
            if dmax > 0:
                sp = {i: (max(self.settings.sync_min_speed, int(round(speed * dist[i] / dmax))) if i in dist else speed)
                      for i in goals}
                ac = {i: ((max(1, int(round(accel * dist[i] / dmax))) if accel > 0 else 0) if i in dist else accel)
                      for i in goals}
                if self._in_flight(bus.serial, goals):  # a joint still moving under an earlier move's registers must
                    ac = {i: accel for i in goals}     # keep a full accel, or it cannot stop for the new goal
                setup = [setup[0], speed_map_command(bus.serial, sp), accel_map_command(bus.serial, ac)]
        if GRIPPER_MOTOR in goals:
            setup.append(torque_limit_command(bus.serial, [GRIPPER_MOTOR], gripper_limit or self.settings.gripper_torque_limit))
        await self._send(setup)
        await self._sleep(0.08)
        off = [m.id for m in self.resolve(bus.serial).motors if m.id in ELROBOT_MOTOR_IDS and not m.torque_enabled]
        if off:
            log.warning("arm %s: torque readback: motors %s read torque OFF after torque-on; no target sent", bus.serial, off)
            return MotionResult("stalled", int((self._clock() - t0) * 1000))

        return await self._arrive(bus, goals, goal, ticket, t0, speed, accel)

    async def _arrive(self, bus: BusSnapshot, goals: dict[int, int], goal, ticket: int, t0: float,
                      speed: int, accel: int) -> MotionResult:
        """Send `goal` (the goal write for `goals`), then wait for arrival: re-command small residuals
        (load sag) up to max_nudges times at one `speed`, relieve blocked motors."""
        commanded = dict(goals)
        final = bus.steps()
        for attempt in range(self.settings.max_nudges + 1):
            if attempt > 0 and self.settings.sync_joints:  # nudges: back to one speed and accel (small residuals)
                await self._send([speed_command(bus.serial, list(commanded), speed),
                                  accel_command(bus.serial, list(commanded), accel)])
            await self._send([goal if attempt == 0 else goal_command(bus.serial, commanded)])
            status, final = await self._wait_settled(bus.serial, goals, final, ticket)
            if status != "settled":
                return MotionResult(status, int((self._clock() - t0) * 1000))
            residual = {i: goals[i] - final[k] for k, i in enumerate(ELROBOT_MOTOR_IDS) if i in commanded and final[k] >= 0}
            off = {i: step_distance(goals[i], final[ELROBOT_MOTOR_IDS.index(i)]) for i in residual}
            blocked = {i: r for i, r in residual.items() if off[i] > self.settings.arrival_tolerance_steps
                       and (i == GRIPPER_MOTOR or off[i] > self.settings.max_nudge_steps)}
            if blocked:
                await self._relieve(bus, blocked, final)
                return MotionResult("stalled", int((self._clock() - t0) * 1000))
            # P-only servos stop short under load; push each goal by its residual and retry.
            if attempt == self.settings.max_nudges:
                worst = max(off.values(), default=0)
                log.info("arm %s: after %d nudges residual steps %s", bus.serial, attempt, {i: residual[i] for i in residual if off[i] > 3})
                if worst <= self.settings.final_tolerance_steps:  # sag left a small residual: good enough, go on
                    return MotionResult("reached", int((self._clock() - t0) * 1000))
                break
            commanded = {i: clamp_to_arc(commanded[i] + residual.get(i, 0), bus.motor(i).range_min, bus.motor(i).range_max)
                         for i in commanded}
        return MotionResult("stalled", int((self._clock() - t0) * 1000))

    async def _relieve(self, bus: BusSnapshot, blocked: dict[int, int], present: list[int]) -> None:
        """Motors that stopped against something: stop pushing. An arm joint's goal becomes where it
        stopped; the gripper's goal a bounded squeeze past where the jaws stopped (keeps the grip)."""
        goals = {}
        for k, i in enumerate(ELROBOT_MOTOR_IDS):
            if i not in blocked or present[k] < 0:
                continue
            push = 0
            if i == GRIPPER_MOTOR:
                sq = self.settings.gripper_squeeze_steps
                push = int(clamp(blocked[i], -sq, sq))
            goals[i] = clamp_to_arc(present[k] + push, bus.motor(i).range_min, bus.motor(i).range_max)
        if goals:
            log.info("blocked motors relieved %s (residual steps %s)", goals, blocked)
            await self._send([goal_command(bus.serial, goals)])

    async def _wait_settled(self, serial: str, goals: dict[int, int], last: list[int], ticket: int) -> tuple[str, list[int]]:
        """Poll until reached, settled (stopped short), timeout (still moving) or unknown.

        Arrival is judged on the commanded motors only (a gripper command sent mid-move must not
        be marked stalled because the arm is still travelling); settling looks at every motor,
        so the call returns once the whole arm is still.
        """
        tol = self.settings.arrival_tolerance_steps
        t0 = self._clock()
        deadline = t0 + self.settings.motion_timeout_s
        stable_since = t0
        final = list(last)
        anchor = list(last)  # positions when the arm last looked still: slow creeping drifts away from it
        while True:
            if self._superseded(serial, ticket):  # a newer command took over: stop watching, its goals win
                return "unknown", final
            age = self.client.frame_age_ms()
            if not self.client.connected or age is None or age > self.settings.stale_after_ms:
                return "unknown", final
            latest = find_arm(self.client.buses(), serial)
            if latest is None:  # the bus dropped off the station (USB unplugged): arrival can no longer be judged
                return "unknown", final
            now_steps = latest.steps()
            # still = within jitter of where the still period began (not of the previous 20 ms sample: a joint
            # creeping < 2 steps per sample toward its goal is still moving; 2026-12-06 J6 was cut 164 steps short)
            if any(step_distance(a, b) > self.settings.settle_jitter_steps for a, b in zip(now_steps, anchor)):
                stable_since = self._clock()
                anchor = list(now_steps)
            final = now_steps
            if all(step_distance(final[k], goals[i]) <= tol for k, i in enumerate(ELROBOT_MOTOR_IDS) if i in goals):
                return "reached", final
            if (self._clock() - stable_since >= self.settings.settle_window_s
                    and self._clock() - t0 >= self.settings.settle_min_s):  # a slow start is not a stop
                return "settled", final
            if self._clock() >= deadline:
                return "timeout", final
            await self._sleep(0.02)
