# elrobot-ik

HTTP API that solves inverse kinematics for the ElRobot follower arm and drives it through a NormaCore station.

It serves a JSON API under `/api/v1`, the same operations as MCP tools at `/mcp`, the robot URDF at `/urdf`, and Swagger at `/docs`. There is no web UI; the station's own page at `http://localhost:8889/` shows the arm.

## Requirements

- Python 3.12 (placo wheels; 3.13 is not supported yet) and [uv](https://docs.astral.sh/uv/). placo ships wheels for macOS (Intel and Apple silicon) and Linux (x86_64, aarch64) only; on Windows use WSL.
- A running station with `--web` (WebSocket on port 8889) and a calibrated ElRobot bus. Calibrate in the station UI: Calibration page, Auto Calibrate, then Freeze. Until every motor has a frozen range, this API answers 409 `not_calibrated` on any request that would move the arm. Solving without moving still works.

## Run

```bash
uv sync
STATION_URL=ws://localhost:8889/api IK_PORT=8020 uv run elrobot-ik
# Swagger UI: http://localhost:8020/docs
```

The default port is 8010. On a Mac with OrbStack, 8010 and 8011 may already be forwarded to containers, hence `IK_PORT` above.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `STATION_URL` | `ws://localhost:8889/api` | Station WebSocket endpoint |
| `IK_HOST` / `IK_PORT` | `0.0.0.0` / `8010` | Where this API listens |
| `ARM_TORQUE_LIMIT` | `1000` | Torque limit of the arm motors (0–1000 = 0–100 %) written at the start of every move. The Station leaves 500 after a calibration Save, too weak for a 7.4 V shoulder to lift the arm. The servos' overload protection still applies |
| `MOTION_SPEED` / `MOTION_ACCEL` | `400` / `8` | Default speed (steps/s) and acceleration (× 100 steps/s²) of the motor with the longest way. Every other motor gets the same fraction of both, so all ease in, ease out and arrive together |
| `STALE_AFTER_MS` | `500` | Reject requests when motor state is older than this |

## Arm id

Every arm route takes the arm's bus serial from `GET /api/v1/arms`. That one call returns every arm with its `role` (`follower`, the one to drive; `leader`, the teleoperation handle; set per arm on the Station page, else guessed from the supply voltage: 12 V follower, 5-7.4 V leader, see `role_source`), torque state, joints and the current tool point pose. There is no default arm.

## Coordinates

World frame: origin on the base yaw axis (the center of the base motor) at table level, X forward (the way the arm faces at its zero pose), Y left, Z up. Measure table coordinates from the base motor's rotation axis. The URDF base link origin is 0.0425 behind this point.

The tool point is the center of the closed jaws' tip edge, 0.104 beyond the wrist frame. The jaws are parallel: `gripper` 0 is closed (0 mm), 1 is open (50 mm), and the fingers are about 45 mm deep from the tip edge to the palm. With the gripper vertical, the shoulder-to-wrist links span 0.26, so a vertical gripper reaches about 0.20 from the base at z 0.05-0.08, less when higher. Farther targets come back 422 `unreachable`.

## API documentation

- Swagger UI (try requests): `http://localhost:8020/docs`; ReDoc: `http://localhost:8020/redoc`; schema: `http://localhost:8020/openapi.json`
- Agent guide: `AGENTS.md` (also served as the MCP resource `elrobot://guide`)

## Endpoints (`/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Station connection and frame age |
| GET | `/arms` | Every arm: `id`, `role`, `calibrated` (and `uncalibrated_motors`: the motor ids without a saved range), `torque_enabled`, tool point `pose` (position, rpy, jaw rotation), `gripper` opening, `joints` (angle, steps) |
| POST | `/arms/{id}/move-to` | `{position, orientation: {rpy | quaternion}, gripper?, execute=false, speed?, accel?}` full pose |
| POST | `/arms/{id}/gripper` | `{open, speed?, accel?}` open (1) or close (0) the jaws |
| POST | `/arms/{id}/torque` | `{enabled}` hold or release all motors |
| POST | `/arms/{id}/hold` | Emergency stop: every motor's goal becomes its present position; torque stays on, the arm does not drop |
| GET | `/cameras` | Cameras with `id`, name and frame size |
| GET | `/cameras/{id}/image` | Newest frame as JPEG (decoded from the station's VP8 chain, or stored JPEG) |
| GET | `/urdf` | The robot's URDF XML (`?variant=model` adds the tool frame and table box); meshes under `/urdf/assets/` |

Executing a move first releases the arm from the station's leader→follower mirroring, so the leader stops overriding it.

`gripper` is 0 (closed) to 1 (open); omitted keeps the current opening. A close that returns `stalled` has met an object: the service then sets the gripper's goal a small fixed squeeze (`gripper_squeeze_steps`, 60 steps) past where the jaws stopped, so it holds without straining, and every gripper move runs with its torque capped (`gripper_torque_limit`, 50 %). A close to 0 that returns `reached` gripped nothing. Orientation in `move-to` is the tcp frame in world coordinates; the gripper approach axis is the frame's +Y, so `rpy: {roll: -1.5708, pitch: 0, yaw: 0}` points it down, and `yaw` turns the jaws about the vertical.

Example, solve only:

```bash
curl -s localhost:8020/api/v1/arms/5AB9067054/move-to -H 'content-type: application/json' \
  -d '{"position": {"x": 0.20, "y": 0.05, "z": 0.05}, "orientation": {"rpy": {"roll": -1.5708, "pitch": 0, "yaw": 0}}}' | jq .
```

Add `"execute": true` to move; `motor_steps` in the solve-only response is exactly what an execute would write (motor 8, the gripper, is only written when `gripper` is given). The call returns when every commanded motor is within 15 steps of its goal (`motion.status = "reached"`). The servos run P-only and stop a little short under load, so when they settle a little outside tolerance (at most 60 steps, `max_nudge_steps`, on a 12 V arm; scaled by 12 V / supply voltage, at most twice, for weaker servos: 97 steps on a 7.4 V arm) the goals are re-sent corrected by the residual, up to twice; if the arm still stops short the status is `"stalled"`. A motor that stops further short than that is blocked (jaws on the table, an object in the way): it is never pushed further, which would hold it at full torque until its overload protection cuts the output and the arm drops. Its goal is set to where it stopped and the status is `"stalled"`. `"timeout"` means the arm was still moving after 8 s. If the station disconnects, stops publishing state, or loses the arm's bus after the goal was sent, or a newer command for the arm takes over, the status is `"unknown"`: the service stopped watching before the move ended. Every solution is checked for self-collision and table collision at the target and along the way before anything is sent. One command drives an arm at a time, and the newest wins: an `execute`, gripper or torque request that arrives while the arm is moving stops the motion in flight and runs instead. Solve-only requests are always allowed.

## Errors

404 unknown arm or camera (`context.candidates` lists the known ids); 409 `not_calibrated`, `motor_error`; 422 `unreachable`, `collision`, `invalid_gripper`, or `invalid_request` for a malformed body; 415 `unsupported_codec` (the station stores camera frames in a codec other than VP8 or JPEG); 500 `limit_violation` (solver inconsistency, nothing is sent); 503 `station_disconnected`, `no_frame`, `stale_frame`. Bodies are `{"error", "detail", "context"}`.

## For AI agents: AGENTS.md and the MCP endpoint

`AGENTS.md` is the operating guide for agents: coordinate frame, safety rules, reach limits, endpoint semantics, a pick sequence, and repository conventions. The same operations are exposed as MCP tools at `http://localhost:8020/mcp` (Streamable HTTP, stateless): `health`, `list_arms`, `move_to`, `set_gripper`, `set_torque`, `hold`, `list_cameras`, `get_camera_image`, and the resource `elrobot://guide` (AGENTS.md). Register in Claude Code:

```bash
claude mcp add --transport http elrobot http://localhost:8020/mcp
```

## Development

```bash
uv run pytest       # no hardware needed
uv run ruff check   # lint (config in pyproject.toml)
```

Neither the robot model nor the protobuf stubs are kept here: when `uv sync` builds the package, `hatch_build.py` copies `hardware/elrobot/simulation/` (URDF and meshes) into `src/elrobot_ik/urdf/` and generates the stubs under `src/elrobot_ik/station/proto/` from the repo's `protobufs/` with the `protoc` bundled in `grpcio-tools` (a build-only dependency). So this example must be built from inside a norma-core checkout, and after a change to the model or the `.proto` files run `uv sync --reinstall-package elrobot-ik`.
