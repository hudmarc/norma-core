"""HTTP routes. Thin: validate, call ArmService, shape the response.

Every route is async on purpose: a sync route would run in a threadpool and
touch the shared placo model outside the service's model lock.
"""
from __future__ import annotations

import functools
from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from elrobot_ik import URDF_PATH
from elrobot_ik.api.schemas import (
    ArmOut,
    CameraInfo,
    GoalsRequest,
    GoalsResponse,
    GripperRequest,
    GripperResponse,
    HoldResponse,
    MotionOut,
    MoveToRequest,
    PoseOut,
    SolveResponse,
    TorqueRequest,
    TorqueResponse,
)
from elrobot_ik.kinematics.model import urdf_xml
from elrobot_ik.kinematics.transforms import make_transform
from elrobot_ik.service import ArmService, SolveOutcome, pose_dict

router = APIRouter(prefix="/api/v1")


def get_service(request: Request) -> ArmService:
    return request.app.state.service


def solve_response(out: SolveOutcome) -> SolveResponse:
    """The public shape of a solve/execute outcome, shared by HTTP and MCP."""
    return SolveResponse(
        reachable=True,
        executed=out.executed,
        pose=PoseOut(**pose_dict(out.tcp_pose)),
        joint_angles_rad=out.joint_angles_rad,
        motor_steps=out.motor_steps,
        motion=MotionOut(**out.motion.public()),
    )


@router.get("/health", tags=["service"], summary="Service and station health")
async def health(request: Request) -> dict:
    """Whether the station WebSocket is connected and how old the latest motor state is.
    Requests that need an arm answer 503 when the station is disconnected or the state is
    older than 500 ms.
    """
    return get_service(request).health()


@router.get("/arms", tags=["arms"], summary="Arms on the station, with their state", response_model=list[ArmOut])
async def list_arms(request: Request) -> list[dict]:
    """Every ElRobot arm the station sees, in one record each: `id` (bus serial, used in every
    other arm route), `role` (`follower`, 12 V supply, the one you drive; `leader`, the
    teleoperation handle), `calibrated`, `torque_enabled`, `pose` of the tool point (center of
    the closed jaws' tip edge: `position` in m, world frame; `rpy` in rad; `rotation_deg`, the
    jaw-opening direction about the vertical, 0 = forward), `gripper` (0 closed .. 1 open) and
    `joints` (per motor: angle in radians, URDF convention, and raw servo steps). An arm that is
    not calibrated in the station UI is listed with `calibrated: false` and null pose, gripper
    and angles.
    """
    return await get_service(request).list_arms()


@router.post("/arms/{arm_id}/move-to", response_model=SolveResponse, tags=["motion"],
             summary="Full 6-DOF tool pose")
async def move_to(arm_id: str, body: MoveToRequest, request: Request) -> SolveResponse:
    """Move the tool point (center of the closed jaws' tip edge) to `position` with the tool
    frame oriented by `orientation` (exactly one of `rpy` in radians or `quaternion` xyzw). The
    gripper approach axis is the tool frame's +Y: `rpy {roll: -1.5708, pitch: 0, yaw: θ}` points
    it straight down with the jaws turned by θ (0 = fore-and-aft, 1.5708 = sideways). `gripper`
    0..1 also opens/closes (omit = keep). `seed_rad` (8 angles) starts the IK, and for solve-only
    the path check, from a planned pose instead of the present one; `nearest: true` keeps the
    solution closest to that seed (one arm configuration across chained waypoints).

    `execute: false` (default) only solves; `motor_steps` is what an execute would write.
    `execute: true` releases the arm from leader mirroring, drives it and waits.
    `motion.status`: `reached`, `stalled` (servos stopped short, or the jaws met something),
    `timeout` (still moving after 8 s), `unknown` (station data lost, or a newer command for
    this arm took over), `not_executed`. Errors: 422 `unreachable` / `collision`,
    409 `not_calibrated` / `motor_error`, 503 station problems.
    """
    T = make_transform(body.orientation.to_rotation(), (body.position.x, body.position.y, body.position.z))
    out = await get_service(request).move_to(
        arm_id, T, gripper=body.gripper, execute=body.execute, speed=body.speed, accel=body.accel,
        seed=body.seed_rad, nearest=body.nearest,
    )
    return solve_response(out)


@router.post("/arms/{arm_id}/goals", response_model=GoalsResponse, tags=["motion"],
             summary="Joint goals, synchronized, optionally without waiting (blending)")
async def goals(arm_id: str, body: GoalsRequest, request: Request) -> dict:
    """Drive motors 1-7 to `joints_rad` (no IK). Every joint gets its own servo speed (by its distance to go
    from where it is; the lead joint gets `speed`) so all of them arrive together along the straight joint-space
    line, and the request's `accel`. Checked first: joint limits, collision at the goal and along that line.
    `wait: false` returns right after the goals are written (`motion.status: sent`): send the next goal before
    this one is reached for one continuous motion, and the last one with `wait: true`. The gripper is never
    written unless `gripper` (0..1) is given: then the jaws move to that opening during the segment. Pass the
    returned `ticket` as `after_ticket` with the next goals: if a HOLD (or any other command)
    took the arm in between, they are refused with 409 `superseded`. Stop with `POST /hold`. Errors as move-to
    (422 `collision` / `limit_violation`, 409, 503).
    """
    return await get_service(request).drive_joints(arm_id, body.joints_rad, speed=body.speed, accel=body.accel,
                                                   wait=body.wait, after_ticket=body.after_ticket, gripper=body.gripper,
                                                   sync=body.sync)


@router.post("/arms/{arm_id}/gripper", tags=["motion"], summary="Open or close the jaws", response_model=GripperResponse)
async def gripper(arm_id: str, body: GripperRequest, request: Request) -> dict:
    """Moves the gripper motor only; the arm stays where it is. `open` 0 = closed, 1 = fully
    open. `motion.status` `stalled` on closing means the jaws met an object (or the stop).
    """
    return await get_service(request).set_gripper(arm_id, body.open, speed=body.speed, accel=body.accel,
                                                  max_load_pct=body.max_load_pct)


@router.post("/arms/{arm_id}/torque", tags=["motion"], summary="Hold or release all motors", response_model=TorqueResponse)
async def torque(arm_id: str, body: TorqueRequest, request: Request) -> dict:
    """`enabled: false` releases every motor so the arm can be moved by hand (it sags under
    gravity). `enabled: true` holds the arm where it is and releases it from leader mirroring.
    """
    return await get_service(request).set_torque(arm_id, body.enabled)


@router.post("/arms/{arm_id}/hold", tags=["motion"], summary="Stop the arm where it is (emergency stop)",
             response_model=HoldResponse)
async def hold(arm_id: str, request: Request) -> dict:
    """Writes every motor's present position as its goal, so a move in flight stops where it is.
    Torque is left on: unlike `torque {enabled: false}`, the arm does not drop. Any request still
    watching a motion returns `motion.status: unknown`.
    """
    return await get_service(request).hold(arm_id)


@router.get("/cameras", tags=["cameras"], summary="Cameras on the station", response_model=list[CameraInfo])
async def list_cameras(request: Request) -> list[dict]:
    """USB cameras the station is streaming, with the `id` for `/cameras/{camera_id}/image`
    and the frame size.
    """
    return await get_service(request).list_cameras()


@router.get("/cameras/{camera_id}/image", tags=["cameras"], summary="Latest camera image (JPEG)",
            responses={200: {"content": {"image/jpeg": {}}, "description": "the newest frame"}})
async def camera_image(camera_id: str, request: Request) -> Response:
    """The newest frame from one camera as `image/jpeg`; `X-Camera-Width`, `X-Camera-Height`
    and `X-Camera-Stamp-Ns` headers describe it. With the station's default `codec: vp8` the
    frame is decoded from its VP8 keyframe chain; with `codec: jpeg` it is served as stored.
    404 for an unknown camera, 503 while the camera has not published a decodable frame,
    415 if the station stores another codec.
    """
    jpeg, meta = await get_service(request).camera_image(camera_id)
    headers = {"X-Camera-Width": str(meta["width"]), "X-Camera-Height": str(meta["height"]),
               "X-Camera-Stamp-Ns": str(meta["stamp_ns"]), "Cache-Control": "no-store"}
    return Response(jpeg, media_type="image/jpeg", headers=headers)


MESH_BASE = "/urdf/"  # where app.py mounts the URDF directory


@functools.cache
def _urdf_text(with_frames: bool) -> str:
    return urdf_xml(URDF_PATH, with_frames=with_frames, mesh_base=MESH_BASE)


@router.get("/urdf", tags=["arms"], summary="Robot URDF (XML)")
async def urdf(variant: Literal["raw", "model"] = Query("raw", description="raw: the ElRobot follower URDF as shipped; model: with the injected `tcp` tool frame and `table_surface` collision box used by this service")) -> Response:
    """The kinematic model this service uses. Mesh paths are absolute on this server
    (`/urdf/assets/*.stl`), so the XML loads straight into a URDF viewer from any URL.
    """
    return Response(_urdf_text(variant == "model"), media_type="application/xml")
