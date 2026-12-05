# STATUS

## P0: discovery and scaffolding (2026-12-05)

Acceptance: `python -m robot_pick.app.cli --help` runs ✅. TODOs: P0-1, P0-2, P0-5 answered; P0-3 answered
except the camera mount; **P0-4 open** (depth model not found on this machine).

Machine: MacBook Pro 2019-class, 6-core Intel i7, 16 GB, AMD Radeon Pro 5300M (4 GB), macOS 26.7.

### P0-1: how the station exposes joint control and state

- Servos: **8 × Feetech ST3215** (12-bit, 4096 steps/rev) on one bus, serial `5B8E113005`
  (`/dev/cu.usbmodem5B8E1130051`), the follower arm.
- Station: Rust binary (`target/release/station --web`). The API is **protobuf over a WebSocket** at
  `ws://localhost:8889/api`, reading and writing normfs queues. Motor state is a published stream. Commands
  are `StationCommandsPack` → `DriverCommand` → `st3215.Command.sync_write` (register address and per-motor
  bytes: torque enable, goal speed, acceleration, goal position).
- **There's already a working Python client:** `../elrobot-ik-api` (`elrobot_ik.station.client`,
  `commands.py`, `calibration/mapper.py`). It runs as an HTTP API on `:8020` with:
  - `GET /arms`: joints (steps and radians), tool pose and gripper opening.
  - `POST /arms/{id}/move-to`: placo IK, with self-collision and table-collision checks at the target and
    along a straight joint path. It moves with servo speed and acceleration, then reports
    reached/stalled/timeout.
  - Gripper and torque control, and camera frames.
- **Gap:** no route streams raw joint targets at 30–50 Hz (P5 executor). Options, decided in P1:
  1. Add a `move-joints` / `stream-joints` route to elrobot-ik.
  2. Write a RealArm that imports elrobot-ik's station client directly.
- **NumPy conflict:** elrobot-ik pins `numpy>=2`, but PyTorch on this Intel Mac (2.2.2, the last release)
  needs `numpy<2`. Perception and arm control therefore can't share one environment. Talking to elrobot-ik
  over HTTP avoids this.
- Station data folder: start the station from `software/station/bin/station`, which holds the **frozen
  arm calibration**. Started from anywhere else, it makes a fresh `station_data` and the arm shows as
  uncalibrated.

### P0-2: joints, order, units, offsets, gripper

| Motor | URDF joint | Limits (deg) |
|---|---|---|
| 1 | rev_motor_01 (base yaw) | −88.9 … 88.9 |
| 2 | rev_motor_02 | −92.4 … 92.4 |
| 3 | rev_motor_03 | −100.9 … 100.9 |
| 4 | rev_motor_04 | −100.5 … 100.5 |
| 5 | rev_motor_05 | −150.1 … 186.3 |
| 6 | rev_motor_06 | −78.9 … 101.1 |
| 7 | rev_motor_07 (wrist roll) | −183.4 … 156.6 |
| 8 | rev_motor_08 (gripper gear) | 0 … 126.2, with two mimic prismatic jaws |

- **Arm DoF:** 7, plus the gripper.
- **Velocity:** the URDF lists 4.71 rad/s for each joint.
- **Units:**
  - The API works in radians.
  - The servos work in steps (0–4095).
  - The mapping is linear over each motor's frozen calibration arc (`range_min..range_max`) onto the URDF
    limits, with a per-joint direction sign (`JOINT_DIRECTIONS` in elrobot-ik `calibration/mapper.py`).
  - Zero offsets therefore come from the station's Auto Calibrate. No separate jog-to-pose procedure is
    needed unless FK is visibly off (check in P1).
- **Gripper:** 0 = closed (0 mm), 1 = open (50 mm). The fingers are about 45 mm deep.
- **Tool point:** centre of the closed jaws' tip edge, 0.104 m beyond the wrist frame.
- **Reach:** a vertical gripper reaches about 0.20 m from the base at z 0.05–0.08 m.
- **Accuracy:** about 1–2 cm (elrobot-ik's own figure).
- **BASE frame** (also elrobot-ik's world frame): origin on the base yaw axis at table level, X forward,
  Y left, Z up. The URDF base_link origin is 0.0425 m behind that point.

### P0-3: cameras

- **Hardware:** two identical UVC webcams, "KD-USB Cameras" (VID 0x2C7F, PID 0x4A60). There are also the
  built-in FaceTime camera and an iPhone (Continuity Camera).
  - OpenCV indexes 0, 1 and 3 give 1920×1080; index 2 gives 1280×720. Which index is which device isn't
    verified yet.
  - The station also captures both KD cameras, at 398×224 VP8 (`/api/v1/cameras`).
  - OpenCV and the station can open the cameras at the same time on macOS (verified).
- **Not a stereo module:**
  - The two views come from different positions and different angles (ORB matches: median shift
    +31 px horizontally and 7 px vertically at 640 px width). Cam 1 is tentatively the left one.
  - There's strong wide-angle distortion.
  - Not rectified, no intrinsics, baseline unknown, not hardware-synced.
- **Frame rate:** OpenCV reports 5 fps at 1080p (not measured yet).
- **Mount:** fixed in the world (eye-to-base), at the table edge looking across the table. **Open
  question:** where is the arm relative to the cameras? It wasn't in the frames I grabbed.
- **Existing work:** `../voice-pick/table_vision.py` already does single-camera table positions with a
  4-dot homography, plus YOLO and colour detection. In the MuJoCo sim it reached about 2–3 mm error.

### P0-4: depth model: **open**

There's no stereo-depth model in this repo, and none on disk that I could find. The only candidate is
`~/Downloads/real_time_stereo_depth_map_studio.html` ("StereoVision Studio: Dual Camera Depth & Overlay"),
a browser page I haven't read further. **Needed from the team:**
- where the model is,
- its input (rectified pair? which resolution?),
- whether its output is metric or disparity,
- its runtime (it has to run on MPS or CPU here).

### P0-5: GPU and PyTorch

- **No CUDA.**
- PyTorch **2.2.2**, the last release with Intel-Mac wheels. It needs Python ≤ 3.12 and NumPy < 2.
- **MPS works on the AMD 5300M:** a 2048² fp32 matmul takes 6.9 ms (~2.5 TFLOP/s), against 122 ms on the
  CPU (~0.14 TFLOP/s).
- Expect Grounding DINO + SAM to take seconds per frame here.
- Newer `transformers` releases may require torch > 2.2; check when picking model versions in P3.

### What was built

- `robot_pick/` package skeleton (`arm`, `kin`, `perception`, `memory`, `planning`, `agent`, `app`).
- `config.yaml`, `pyproject.toml` + `uv.lock`, and `requirements.txt` (exported from the lock).
- CLI commands:
  - `doctor`: read-only checks of the station, the arm API, calibration, cameras and torch.
  - `viz-hello`: logs a base frame, a table grid and the reach arc to Rerun.
- `tests/test_smoke.py`: 10 tests, all passing.

### What's hacked

- **Rerun pinned to 0.23.1 on Intel Mac:** that's the last release with an x86_64 macOS wheel. pyarrow is
  capped below 21 because of NumPy 1.x. Other platforms resolve to rerun 0.45.
- **Viewer start:** `viz.init` starts the bundled viewer itself, because `rr.spawn()` hung or couldn't find
  the binary.
- **torch not installed in this environment yet:** it goes in with perception in P2.

### Decisions needed before P1

1. **Time budget:** 4 h against about 18 h of phases. What gets cut?
2. **Depth:** where is the depth model (P0-4)? Or use the table-plane homography (no depth) as the
   fast path for P3?
3. **Reuse elrobot-ik:** reuse it for FK/IK/collision/motion instead of writing `kin/` and `arm/driver.py`
   from scratch? If so, add a joint-streaming route to it?
4. **Camera mount:** where is the arm relative to the two cameras?
