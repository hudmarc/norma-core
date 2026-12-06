"""Pydantic models for the HTTP API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from elrobot_ik.config import ACCEL_RANGE, SPEED_RANGE


class Vec3(BaseModel):
    x: float
    y: float
    z: float


class Quaternion(BaseModel):
    x: float
    y: float
    z: float
    w: float


class RPY(BaseModel):
    roll: float
    pitch: float
    yaw: float


class Orientation(BaseModel):
    quaternion: Quaternion | None = None
    rpy: RPY | None = None

    @model_validator(mode="after")
    def exactly_one(self) -> Orientation:
        if (self.quaternion is None) == (self.rpy is None):
            raise ValueError("orientation needs exactly one of 'quaternion' or 'rpy'")
        return self

    def to_rotation(self):
        """3x3 rotation matrix of the tool frame in the world frame."""
        from elrobot_ik.kinematics.transforms import quaternion_to_rotation, rpy_to_rotation

        if self.quaternion is not None:
            q = self.quaternion
            return quaternion_to_rotation(q.x, q.y, q.z, q.w)
        r = self.rpy
        return rpy_to_rotation(r.roll, r.pitch, r.yaw)


class ServoOptions(BaseModel):
    speed: int | None = Field(default=None, description=f"servo goal speed, clamped to {SPEED_RANGE[0]}..{SPEED_RANGE[1]} (default 600)")
    accel: int | None = Field(default=None, description=f"servo acceleration, clamped to {ACCEL_RANGE[0]}..{ACCEL_RANGE[1]} (default 30)")


class MotionOptions(ServoOptions):
    gripper: float | None = Field(default=None, ge=0.0, le=1.0, description="0 = closed, 1 = open; omitted keeps the current opening")
    execute: bool = Field(default=False, description="false: solve only; true: also move the arm")


class MoveToRequest(MotionOptions):
    model_config = ConfigDict(json_schema_extra={"example": {"position": {"x": 0.16, "y": 0.0, "z": 0.05}, "orientation": {"rpy": {"roll": -1.5708, "pitch": 0, "yaw": 0}}, "execute": False}})

    position: Vec3
    orientation: Orientation
    seed_rad: list[float] | None = Field(
        default=None, min_length=8, max_length=8,
        description="IK start (8 angles, rad) instead of the present joints; for a solve-only request also the "
                    "start of the path check (plan a later waypoint). An execute always checks from the present joints.")
    nearest: bool = Field(default=False, description="pick the solution closest to the seed (stay on one arm configuration) "
                                                     "instead of the one farthest from joint limits")


class GripperRequest(ServoOptions):
    model_config = ConfigDict(json_schema_extra={"example": {"open": 0.0}})

    open: float = Field(ge=0.0, le=1.0, description="0 = closed, 1 = fully open")
    max_load_pct: float | None = Field(None, ge=1.0, le=70.0, description=(  # 70: operator, thin tea-bag tab
        "Grip force cap: the gripper servo's torque limit for this move, in % of its maximum. The jaws stop "
        "wherever the object pushes back this hard. Default: the service setting (50 %)."))


class GoalsRequest(ServoOptions):
    model_config = ConfigDict(json_schema_extra={"example": {"joints_rad": [0, -0.5, 0.2, 0.3, 0, 1.2, 0], "speed": 450, "accel": 10, "wait": False}})

    joints_rad: list[float] = Field(min_length=7, max_length=8, description=(
        "joint goals for motors 1-7 (rad, URDF convention); an 8th value (gripper) is ignored: use `gripper`"))
    wait: bool = Field(default=False, description=(
        "false: return as soon as the goals are written (motion.status `sent`), so the next goal can be blended in "
        "before this one is reached; true: wait for arrival like move-to"))
    gripper: float | None = Field(default=None, ge=0.0, le=1.0, description=(
        "jaw opening (0 closed .. 1 open) to reach during this segment, moved with the arm; omitted: the gripper is "
        "not written (a grip on an object survives)"))
    sync: bool = Field(default=True, description=(
        "true: each joint's speed scaled to its distance to go (all arrive together, straight joint line); false: every "
        "joint at `speed` (short moves finish first, as move-to)"))
    after_ticket: int | None = Field(default=None, description=(
        "the `ticket` of the previous /goals call of the same blended motion: refused with 409 `superseded` if any "
        "other command (HOLD, a move, the gripper, torque) took the arm since"))


class TorqueRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"enabled": False}})

    enabled: bool


class PoseOut(BaseModel):
    position: Vec3
    rpy: RPY
    rotation_deg: float


class MotionOut(BaseModel):
    status: str = Field(description="reached | stalled | timeout | unknown | not_executed")
    duration_ms: int


class SolveResponse(BaseModel):
    reachable: bool = Field(description="always true in a 200 response; an unreachable target is a 422")
    executed: bool
    pose: PoseOut = Field(description="tool point pose of the solution (where the arm is after a successful execute)")
    joint_angles_rad: list[float]
    motor_steps: list[int] = Field(description="servo goal steps per motor 1..8 (what execute writes); empty on an uncalibrated arm")
    motion: MotionOut


class JointOut(BaseModel):
    motor: int = Field(description="servo id 1..8")
    angle_rad: float | None = Field(description="joint angle, URDF convention; null until the arm is calibrated")
    steps: int = Field(description="raw servo position")
    torque_enabled: bool = Field(default=True, description="this motor holds torque")
    voltage_v: float = Field(default=0.0, description="supply voltage the motor measures (follower arms: ~12 V)")
    error: str | None = Field(default=None, description="why the station flags this motor, e.g. 'status register: "
                              "overload' (the servo cut its output); null when healthy")


class ArmOut(BaseModel):
    id: str = Field(description="bus serial; use it as {arm_id}")
    role: str = Field(description="follower (12 V, the one to drive) or leader (teleoperation handle)")
    calibrated: bool = Field(description="every motor has a frozen arc; pose, gripper and angles are null otherwise")
    torque_enabled: bool = Field(description="every motor holds torque")
    pose: PoseOut | None = Field(description="tool point (jaw tip edge center) in the world frame")
    gripper: float | None = Field(description="0 = closed .. 1 = open")
    joints: list[JointOut]


class GripperResponse(BaseModel):
    id: str
    gripper: float
    motion: MotionOut


class TorqueResponse(BaseModel):
    id: str
    torque_enabled: bool


class HoldResponse(BaseModel):
    id: str
    held: bool
    goal_steps: list[int] = Field(description="goal written per motor 1-8 (its present position); -1 = motor missing")


class CameraInfo(BaseModel):
    id: str = Field(description="use it in /cameras/{camera_id}/image")
    name: str
    unique_id: str
    width: int
    height: int


class ErrorBody(BaseModel):
    error: str
    detail: str
    context: dict[str, Any] = Field(default_factory=dict)


class GoalsResponse(BaseModel):
    id: str
    ticket: int = Field(description="pass it as `after_ticket` with the next goals of the same motion")
    goal_steps: list[int] = Field(description="servo goal per motor 1-7 (and 8 when `gripper` was given)")
    speeds: list[int] = Field(description="Goal Speed register written per motor (by distance to go: all arrive together)")
    accels: list[int] = Field(description="Acc register written per motor (the request's, for every joint)")
    duration_s: float = Field(description="expected duration of the synchronized servo profile")
    motion: MotionOut
