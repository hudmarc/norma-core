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

### Decisions (2026-12-05, from the team)

1. **Scope:** cut per section 8. Kept:
   - P1 arm I/O,
   - P2 stereo depth → point cloud,
   - P3 calibration + touch test,
   - basic pick with the lift-over planner,
   - LLM `find_objects` + `execute`.

   Dropped:
   - RRT / shortcut / spline,
   - present/remembered/gone logic beyond `last_seen`,
   - VLM check, captions,
   - hand-eye refinement,
   - voice,
   - fancy UI.
2. **Depth:** build it from a pretrained **CREStereo / HitNet / MobileStereoNet**, zero-shot.
3. **Arm:** reuse the elrobot-ik API and extend it if needed.
4. **Cameras:** **eye-in-hand**. Both are mounted on top of the gripper, looking down into it, and the jaws
   are visible at the bottom of both views. Camera pose in BASE = tool pose (`GET /arms`) · T_tool_cam
   (hand-eye calibration, P3).

## P1: arm I/O + safety: done on the real arm (2026-12-05)

**Works (simulated and read-only):**
- `kin/urdf_model.py`: numpy FK from the arm API's model URDF, in BASE. It matches the API's tool pose
  for the live joints to **0.000 mm**.
- `arm/driver.py`: `RealArm` (HTTP to elrobot-ik) and `SimArm` (twin: same IK solve-only, moves in
  memory), behind one interface.
- `arm/safety.py` `SafeArm`: the only path to motion. It checks, in order:
  - the workspace box,
  - the API's IK and collision verdict,
  - joint limits minus 5°,
  - table clearance of the tool and every link along the path (our FK),
  - a per-move joint change ≤ 120°.

  It caps speed at 20 % (300 steps/s). Real moves need `--real` plus typing `go`. During a real move,
  SPACE or Ctrl+C sends **hold**; then `t` releases torque (the arm drops).
- **arm API extended:** `POST /api/v1/arms/{id}/hold` (also the MCP tool `hold`) writes every servo's
  present position as its goal, with torque left on. Before this, the only stop was torque off, because
  a newer command only stops the API *watching* a move: the servos keep driving to their last goals.
  2 new tests; the elrobot-ik suite is 134 passed, 1 failing (it fails without this change too:
  `test_new_execute_stops_the_running_motion_and_runs_instead`).
- CLI commands:
  - `arm-status`: joints, tool pose, warnings.
  - `arm-twin`: live STL meshes in Rerun.
  - `arm-goto <pose>`: simulated unless `--real`.
  - `arm-gripper`.
  - `arm-hold`.
- Tests: 28 passing, including 11 safety-rule tests on a fake arm.

**Findings:**
- **Reach:** with the gripper vertical, the tool reaches only z ≤ ~0.10 m (x 0.10–0.16). Above that is
  unreachable, also tilted ±20/40°. The named poses were lowered to fit: `home` (16, 0, 6) cm,
  `above_table` (16, 0, 10) cm, `view` (12, 0, 10) cm.
- **The arm's state on 2026-12-05 ~18:00:**
  - torque **off**,
  - tool reading **14 cm below the table**,
  - joint 2 at −93.1°, past its −92.4° limit.

  The API refuses every path from there (collision), and the safety layer reports it. **The arm has to
  be put into a normal upright pose by hand before any real move.**

**Later fixes (after the station calibration was corrected in the station UI):**
- `home` from the start pose was blocked (joint 3 would turn 144°). Added a `ready` transit pose
  (joints 0, −30, 30, 0, 0, 0, 0) and made IK seeded and nearest-first (`seed_rad`, `nearest` on
  `move-to`), so a move keeps the current elbow configuration.
- `view` and `above_table` at z 10 cm put joint 6 at its limit: lowered to z 8 cm.
- Table clearance no longer counts links at a fixed height (base, yaw link, shoulder motors).

**Acceptance (P1): passed on the real arm.** `arm-goto ready home view above_table home --real`, `go`
typed per move: 5/5 moves `reached` (the last one in 1523 ms). Afterwards `arm-status` read the tool
at (15.9, −0.0, 5.8) cm against the (16, 0, 6) cm target. The twin followed in Rerun.
**Not tested yet:** the E-stop (SPACE during a real move). Torque read **off** after the tour.

## P2: cameras → depth → point cloud: done on real hardware (2026-12-05)

**Real-camera results**

Stereo calibration (`calib/stereo.npz`, from 16 pairs, 1920×1080):

| Metric | Value |
|---|---|
| RMS, left / right / stereo | 0.83 / 0.99 / 1.00 px |
| Baseline | **69.7 mm** |
| Angle between cameras | 0.98° |
| Rectified fx | 758 px |
| Row error after rectification | mean 0.36 px, max 1.48 px |
| Camera order | correct (index 1 = left) |

`depth-check`, board at 39 cm, CREStereo-5 240×320, 5 measurements:

| Metric | Value |
|---|---|
| Median error | +0.0 … +0.4 mm |
| Mean \|error\| | 0.9–1.1 mm |
| p90 | 2.0–2.5 mm |
| Model time | ~1.0 s |

**Acceptance:**
- Depth error < 15 mm: ✅ (p90 2.5 mm).
- ≥ 2 Hz: ❌ (~1 Hz). Accepted because the arm observes standing still.

**Not yet checked:** depth at the close range the gripper works at (5–20 cm). The board was at 39 cm.
Capturing calibration pairs was hard because both cameras must see the whole board, and close to the
gripper they share only a small view.

### P2 build notes

**Works:**
- `StereoCamera`: both 1920×1080 at **30 Hz**; the second grab lands ~15 ms after the first (not hardware
  synced, so observe only with the arm still).
- Camera order checked from the jaws' parallax: index 1 = left, index 0 = right, matching
  `config.yaml`. `calib-solve` checks it again and swaps automatically.
- Stereo calibration (`calib-board`, `calib-capture` on :8070, `calib-solve`). On synthetic pairs with
  known geometry it recovers:

  | | Truth | Recovered |
  |---|---|---|
  | Baseline | 60 mm | 60.02 mm |
  | Toe-in | 4° | 4.09° |
  | Stereo RMS | | 0.069 px |
  | Rectified row error | | mean 0.05 px |

  It also detects left/right swapped.
- Depth: pretrained **CREStereo** (PINTO ONNX export, Apache-2.0, 5 iterations) through ONNX Runtime.
  On a synthetic shift it recovers 60 px as 59.8–60.0 px. End to end on a synthetic board at 0.32 m
  (render → rectify → CREStereo → depth vs PnP truth), the **median error is 0.28 mm** (p90 0.88 mm).
- Point cloud: `cloud.py` (depth → points, voxel downsample, rigid transform). `depth-live` shows the
  rectified left image and depth on :8071 and logs the cloud to Rerun. `depth-check` reports stereo depth
  against the board's true geometry, in mm, on the real cameras.
- Tests: 17, all passing (`uv run pytest`).
- Weights: `models/` (git-ignored); download commands are in `perception/depth.py`.

**Model comparison:** synthetic board, rendered → rectified → model → depth vs true geometry; CPU,
model time only (`scripts/compare_depth_models.py`).

| Model (input) | ms | @25 cm median / p90 (mm) | @40 cm median / p90 (mm) |
|---|---|---|---|
| **CREStereo-5 240×320** (default) | 1728 | +0.3 / 0.6 | +0.3 / 1.2 |
| CREStereo-2 240×320 | 954 | +0.6 / 1.6 | +0.3 / 2.2 |
| CREStereo-2 360×640 | 3049 | +404 / 1427 (failed) | +1.4 / 3.8 |
| HitNet middlebury_d400 240×320 | 1201 | +0.1 / 2.8 | +0.8 / 2.0 |
| HitNet middlebury_d400 480×640 | 4055 | +0.2 / 0.8 | +0.2 / 1.8 |
| HitNet flyingthings 240×320 | 1857 | +0.1 / 5.7 | −0.5 / 15.2 |

- The 15 cm case failed for every model because the synthetic board is wider than the view at that
  distance (a test-scene problem, not the models).
- CoreML (GPU) was slower than the CPU for CREStereo (240×320: 1672 vs 1453 ms; 360×640: 7285 vs 4028 ms).
- **No model reaches the plan's ≥2 Hz on this CPU.** The best is ~1 Hz (CREStereo-2). The arm observes
  standing still, so this is acceptable. Swap via `depth.model` in `config.yaml`.
- MobileStereoNet isn't wrapped: only PyTorch weights exist, and two working options were enough.
- Synthetic textures are easy, so the real numbers come from `depth-check`.

**Needs the team:**
1. Use the team's ChArUco board (the hand-eye one, `config.yaml` → `hand_eye_board`). Check that a
   square measures 28 mm; if not, set `hand_eye_board.square_mm`. For a new print, `calib-board` writes
   `calib/charuco_board.png`.
2. Run `uv run robot-pick calib-capture --fresh` and move the board under the gripper cameras until 25
   pairs are saved. Vary distance, tilt and position, and include the 5–30 cm range the arm will work at.
3. Run `calib-solve`.
4. Run `depth-check`, which is the P2 acceptance number.

**Stereo calibration switched to the ChArUco board (2026-12-06):** before, it used a plain 10 × 7
checkerboard, which both cameras had to see whole. That was the hard part of capturing pairs close to
the gripper. It now uses the same ChArUco board as the hand-eye step:
- Corners are matched between the two views by their marker ids. A pair needs ≥ 12 corners seen by
  both cameras, not all on one line, so a patch of the board is enough.
- Both layouts (legacy and new OpenCV) and both board orientations are read, as in hand-eye. The right
  view is always read the way the left one was.
- `depth-check` uses the board too: solvePnP on whatever part is visible.
- The square size defaults to `hand_eye_board.square_mm`; `--square-mm` only overrides it.
- Synthetic test: 14 pairs that each see only part of the board recover the 60 mm baseline to 0.1 mm
  and the 4° toe-in to 0.02°.
- Pairs of the old checkerboard are no longer read (`calib-solve` says so). The existing
  `calib/stereo.npz` stays valid: the board only matters while calibrating.

## P3: hand-eye + touch test (in progress)

- `perception/hand_eye.py`: eye-in-hand calibration with a board flat on the table.
  - The arm visits 12 poses around (13, 0, 7) cm: shifts, yaw ±25°, and the tilts it can reach there
    (sideways ±15°, backwards 15°; forwards runs joint 6 into its limit).
  - At each pose it stores the encoder tool pose and the board corners in the rectified left image.
  - `cv2.calibrateRobotWorldHandEye` solves the camera-in-tool transform and the board-on-table
    transform together.
  - Quality numbers: spread of each view's corners in BASE around the solved board (mm), board
    height above the table, and reprojection error.
- **Real runs (2026-12-05), two problems found and fixed:**
  1. The centre move forced the jaws to yaw 0 and turned joint 7 by 85°, so the board left the view.
     The board had been in view at the arm's own yaw, −84.5°. Every pose now keeps the arm's current
     yaw (`--yaw-deg` overrides). At −84.5° joint 7 stays within ±29° of where it started.
  2. From 7 cm the cameras see only part of the board, and a plain checkerboard has to be seen
     whole. Switched to the team's **ChArUco board**: 9 × 6 squares of 28 mm, DICT_5X5_100, set in
     `config.yaml` → `hand_eye_board`. Every corner is identified by its markers, so a patch with
     ≥ 6 corners over ≥ 2 rows and columns counts. Poses that see too little are skipped, not fatal.
     Uses `cv2.aruco`, which is already in OpenCV 4.11.
- **Board layout (old vs new OpenCV):** OpenCV changed where ChArUco markers sit on boards with an
  even row count (4.6). Read with the other layout, a view is self-consistent, so no check inside one
  view can catch it. Measured on this board: it is always exactly one square along the 9-square side,
  anywhere on the board. Detection therefore tries both layouts (and the board turned 90°). The solve
  shifts layout-legacy readings by that measured square, so mixed views agree, and the camera mount
  does not depend on it. Only `board_origin_cm` can be a square off the printed corner.
- The marker size (21 mm in the config) is not needed: 18 mm and 21 mm prints both read the same.
- Detection on a 1920 × 1080 frame takes ~0.1 s (both layouts, both orientations).
- "Torque off" in `arm-status` was only the gripper motor (8): joints 1–7 had torque on. The API's
  `torque_enabled` is true only when all 8 motors are on.
- In simulation, all 12 poses pass the safety layer (largest joint change 54°, ≥ 5.8 cm clearance).
- Synthetic tests use partial views of the 9 × 6 board only, including views read with mixed layouts.
- CLI:
  - `hand-eye-view`: read-only live view on :8072 with the corners drawn, for placing the board.
  - `hand-eye-capture --real [--fresh] [--yaw-deg D]`: same live view; skips poses that miss the board;
    without `--fresh` it adds to the earlier samples.
  - `hand-eye-solve [--square-mm <measured>]`: writes `calib/hand_eye.npz` (default: the config's 28 mm).
- Tests: 46 passing.

**Hand-eye result on the real arm (2026-12-05):** `calib/hand_eye.npz`.
- 12/12 poses captured, 9–22 corners each (185 in all), yaw −84.2°.
- Camera (rectified left) in the tool frame: (−35.4, −57.1, 64.0) mm, looking along (−0.01, 0.89, −0.45):
  down the approach axis, tilted back toward the jaws.
- Cross-check: the sideways offset, 35.4 mm, matches half the stereo baseline (69.7 / 2 = 34.9 mm),
  as it should for a pair centred on the gripper.
- Consistency: spread 3.7 mm RMS (worst view 5.5 mm). The board solves 3.0 mm below the table.
- Reprojection through the arm chain: 17 px mean, 40 px max. Each view against its own PnP: 0.6–1.1 px.
  - So the images and corners are good. The error is in the arm's reported tool pose: joint
    calibration and FK, about 3–5 mm here.
  - A nonlinear reprojection refinement only went 17 → 15 px and put the board 13 mm under the table,
    so the algebraic solution is kept.
- Fine for the touch test (2 cm). For a few-mm grasp, the arm's own accuracy is the limit, not the cameras.

### P3 part 2: detection, object DB v1, touch test (code done; touch test waiting on the team)

**Detection** (`perception/detect/`): one interface, and `config.yaml` → `detect.backend` picks the backend.
| Backend | Speed | Notes |
|---|---|---|
| `grounding_dino` (default) | ~22–27 s/frame | Hugging Face `grounding-dino-tiny`, image downscaled to 800 px long side. |
| `yolo_world` | ~0.5 s/frame | ultralytics YOLO-World v2 + the CLIP text encoder. |
| `colour` | instant | HSV blobs, no model: for tests and as a fallback. |

- Each backend is one file with `detect(img, prompts) -> [Box2D]`, so adding one means adding a file.
- The config's prompt list is always searched, plus the query's own words.
- Grounding DINO is the default because, on the gripper camera's close top-down view, it found a white
  tube (score 0.42) that YOLO-World missed: 0.05 with the s model, and also missed with the l model.
  On a normal table photo both found a red cup (0.68 / 0.72).
- Boxes covering more than 40 % of the image are dropped: Grounding DINO sometimes boxes the whole scene.
- New dependencies:
  - `torch==2.2.2` and `torchvision==0.17.2` (the last Intel-Mac PyTorch), `ultralytics 8.3`,
    `transformers 4.46` (later versions need a newer PyTorch), and CLIP from a pinned git commit.
  - `opencv-python` is overridden away, so there is only one `cv2` (headless).
  - Weights download on first use: YOLO-World to `models/yolo_world/`, CLIP (338 MB) and Grounding DINO
    (~700 MB) to the user caches.

**From box to object in BASE** (`perception/objects.py`), with no mask model:
- Take the points inside the box that are above the local table and below the jaw tips.
  - The local table height is the median height of a ring of pixels around the box: the stereo table
    error varies by up to ±1 cm across the view.
  - Pixels in the self mask are excluded. The mask (`calib/self_mask.npz`, made by `self-mask` over a
    clear table) marks what the gripper's own cameras see of the gripper: the jaws and fingers.
- Keep the largest connected patch of those points.
- Centroid xy comes from the top band of points only. Using all of them pulls it toward the camera,
  because the camera also sees a side face: 6 mm for a 3 cm cube in the test scene; 2–2.5 mm with the band.
- Each object also gets: top height, a footprint rectangle, mean HSV (hue averaged on the circle) and
  the dominant colour name.

**Depth fix:** pixels in the left image whose match would fall outside the right image are now invalid.
Up close this strip is ~500–700 px wide, and CREStereo had been inventing depth there: the bare table
read as more than 2 cm high in a wedge at the bottom left.

**Real check (read-only, arm at home):**
- Depth over the table, in BASE: median −0.7 mm, 1st–99th percentile ±11 mm. Worst at the edges of the view.
- A white tube on the table, observed twice: (8.4, 10.7) and (8.4, 10.4) cm. It measured
  8.7–8.9 × 2.1–2.3 cm and 1.1–1.2 cm tall. The DB merged the two sightings into one object.
- Before the self mask, the jaws were reported as a 4.4 cm-tall "cube"; with it, they are not.

**Object DB v1** (`memory/db.py`): SQLite in `data/objects.db`, with the plan's `objects` and
`observations` tables.
- Association: same label, same colour, within 3 cm.
- Status:
  - `present`: seen in the latest round.
  - `remembered`: out of view, hidden, or missed once.
  - `gone`: missed twice while it should have been visible. "Should have been visible" means it
    projects inside the image and nothing nearer the camera covers it.
- Queries such as "the red strawberry" match noun words (with plurals) and colour.
- No CLIP embeddings: the cut list drops them, and colour comes from HSV.

**Reach:** a gripper-down hover (view → above → hover, all through the safety layer) reaches 8–16 cm
from the base axis, in front (IK scan). `touch.reach_r_m: [0.09, 0.155]`. The camera sees far more of
the table than the arm can reach. **Since 2026-12-06 this band is informational only:** nothing in the
picker refuses an object for its distance (see the last section).

**Commands:**
- `self-mask`: read-only.
- `observe [--prompt P] [--backend B] [--view --real] [--watch] [--rerun]`: from where the arm is now,
  or from the view pose. The live annotated view is on :8073.
- `objects [query] [--all] [--clear]`.
- `touch <id | query> [--real]`: lift-over, above the object at view height, then down to 2 cm over
  its top.
- `touch-test --real --prompt P [--n 5]`: the acceptance test.
  - Per trial: view pose → place the object → observe → hover → you measure (horizontal offset and gap,
    in cm) → lift.
  - Results go to `data/touch_test.csv`. Pass = 5 trials, each ≤ 2 cm.

Tests: 73 passing.
- A ray-cast scene with a cube, the table and jaws: the cube is located to ≤ 2.5 mm, and the jaws are
  not taken for an object.
- DB association and status, query parsing, the colour backend, the backend switch, the CLI, and the
  left-strip depth mask.

**First real touch-test trial (2026-12-05, red clay, Grounding DINO):**
- Seen at (13.7, −0.9) cm, top 2.0 cm, 5.2 × 3.6 cm.
- Hover target (13.7, −0.9, 4.0) cm; the arm reached (13.3, −0.8, 3.6) cm, sagging 4 mm.
- Hand measurement: 1 cm horizontal, 1.5 cm gap. That is within the 2 cm limit, and the gap matches
  the sag. Trial 2 was not finished.

**Team feedback: no hand measurements, and it must pick.** Changes:
- **Look again from above.** Before descending, the arm moves straight above the first estimate and
  observes again: closer, and in nearly the pose it will act from.
- **Touch test measures itself:**
  - Recorded per trial: (a) how far the close-up estimate moved from the first one, (b) how far the
    arm missed its target (encoders), (c) from the hover pose, where the camera sees the object relative
    to the jaws.
  - Estimated error = (c), or the close estimate vs the reached tool point when the object is hidden
    under the jaws.
  - `--measure` still asks for a hand measurement. The CSV has every number.
- **`pick <query>`** (`planning/grasp.py`):
  - The jaws close along tool X (from the URDF), so the jaws turn to close across the footprint's
    narrow side (PCA long axis + 90°). Of the two equivalent turns, it takes the one nearer the current
    yaw. Roundish objects (length/width < 1.25) keep the current yaw.
  - Opens to the object's width + 1.5 cm, goes to 2 cm above it, then down until the tips are 1.5 cm
    below the top (at most half its height; never lower than 1.2 cm), closes, and lifts.
  - Holding check: the jaws stopped ≥ 3 mm apart (closing on nothing ends at ~0), both after closing
    and after lifting.
  - Results go to `data/picks.csv`. Refused if wider than the jaws open, or flatter than 6 mm.

Tests: 80 passing (grasp turn/height/opening/holding, footprint axis).

**Both cameras are searched (2026-12-05).** Until now only the rectified left image went to the
detector; the right image was used only for depth. Now (`detect.cameras: [left, right]`, any backend):
- The detector runs on both rectified images.
- A right-image box is localized through the one depth map: the left pixels whose point lands in the
  box in the right image (same row, u_right = u_left − fx·B/depth).
- `merge_views`: same label within 3 cm = one object. It keeps the geometry with more 3D points, the
  higher score, and which cameras saw it (`L`, `R`, `LR`). Only merged objects go to the DB.
- The live view (:8073) and `data/observe_last.jpg` show left and right side by side.
- Cost: detection runs twice. Grounding DINO goes from ~25 s to ~50 s per observation on the Intel Mac;
  YOLO-World ~1 s. `cameras: [left]` restores the old behaviour.
- The touch test only hovers above the object (it checks localization, never closes the jaws);
  `pick` is the command that grasps.

Tests: 85 passing (right-camera box on the ray-cast scene, merge of both views, right-only objects).

**YOLO-World saw nothing on a red ball (2026-12-05).** It boxed the ball correctly but scored it 0.04
as "ball", below the 0.1 cut. Asked as "red ball" it scored 0.43 (0.59 at 1280 px). Fix
(`detect.yolo_world.colour_prompts`): every prompt without a colour word is also asked as
"<colour> <prompt>" for red, orange, yellow, green, blue and purple. On that frame: 0.43 left, 0.33 right,
~0.3 s per image after a one-time ~9 s CLIP load per run. Hits are reported under the plain prompt;
the model's colour word is not trusted (it said "orange" in one camera, "red" in the other). Colour still
comes from the pixels. `merge_views` now merges "ball" with "red ball" (same noun, colours agree).

**Frames are saved.** Every observation writes `data/observations/observe_<time>.jpg`: left and right side
by side, a caption with backend, cut and prompts, green boxes for stored objects, red for detections
with no 3D object, grey for near misses with the reason. The log prints the path and, when nothing was
found, the best near misses. `observe` opens the picture (macOS; `--no-open` to skip). The :8073 live
page is only started for `observe --watch`, `touch-test` and `pick`.

Tests: 87 passing.

**Robot tools, HTTP API, Claude agent (P6, 2026-12-05).** See docs/TOOLS.md.
- `agent/tools.py`: `RobotTools` with the plan's tools: describe_scene, find_objects, refresh_view,
  plan_grasp, execute, put_down. Ids in, no coordinates in. Motion is simulated unless `--real`, and
  every real move still asks for `go`.
- `robot-pick serve`: local HTTP API (stdlib, 127.0.0.1:8030, one call at a time).
- `robot-pick agent "grab the red ball"`: Claude tool-use loop (manual loop, so `go` confirmations work).
  Model from ANTHROPIC_MODEL (default claude-sonnet-5-5), refusal fallback "default". Not yet run against
  the API (no credentials on this machine); the loop is tested with a fake client.
- `pick` is now find_and_refine + `grasp_and_lift`, shared with `execute`.
- Added `anthropic` 1.x. Locking needed `[[tool.uv.dependency-metadata]]` for opencv-python: the resolver
  wanted its metadata and building its sdist fails (it is overridden away and never installed).
- SQLite connection is shared across threads (the API's worker threads; calls are serialized).
- Live check (real cameras, simulated motion): the tools ran end to end. plan_grasp refused the clay
  "ball" at 18 cm (reach 9-16 cm).
- The check found duplicates. Fixed:
  - Labels drop the colours we measure ("red ball" -> "ball", colour from the pixels; "white tube" stays).
  - Sightings within 1.5 cm are one object whatever each camera called it; the name follows prompt order
    (the operator's words first).
  - The frame labels each object once.
- Known: a lump of clay gets different names from the zero-shot model ("cup", "ball", "strawberry").
  Asking for it by name (look_for / the query) is what makes the name stick.

Tests: 95 passing.

## Two robots (2026-12-06)

The leader arm `5B61037142` was rebuilt as a second follower. It has 7.4 V servos and its own
USB2.0_CAM1 stereo cameras (1920×1080 at 30 fps, AVFoundation indices 0 and 1).
- **Profiles.** `config.yaml` now has a profile per robot under `robots:`: `elrobot-12v` (the original,
  `5B8E113005`) and `elrobot-7v4`. Each has its own calibration folder, `calib/<name>/`, and its own
  object memory, `data/<name>/objects.db`.
- **Original robot's files.** The calibration results named above (`calib/stereo.npz`,
  `calib/hand_eye.npz`, the self mask) moved to `calib/elrobot-12v/`.
- **Choosing the profile.** `serve` and every command pick the profile whose arm is connected.
  `--robot` overrides that, and the Robot Pick page can switch.
- **Same workflow.** Every robot is calibrated with the same commands, each with its own
  `--robot <name>`, and its files go to its own `calib/<name>/`. The stereo calibration that
  overwrote `calib/stereo.npz` on 2026-12-06 was the new robot's, so it moved to `calib/elrobot-7v4/`.
  The old robot's committed file went back to `calib/elrobot-12v/`. `elrobot-7v4` still needs its
  hand-eye and self-mask calibration.
- **Arm role.** Leader or follower is now stored per arm on the Station: the Role picker on each arm's
  card on the Station page, kept across restarts in the `st3215/roles` queue. Auto guesses from the
  supply voltage, which reads the rebuilt 7.4 V arm as a leader, so it is set to Follower there. The
  arm API's `GET /arms` reports `role` and `role_source` (`station` or `voltage`) and
  `uncalibrated_motors`. The Robot Pick page asks to set the role when the active robot's arm is a
  leader. The `FOLLOWER_ARMS` setting is gone.
- **Motor 7 calibration.** Motor 7 (the wrist roll) was once saved with a 52-step range, which made the
  arm "not calibrated". Auto Calibrate drives motor 7 with a current limit of 15, and on 7.4 V servos it
  may stall at once. Check that every motor goes 0–100 % before Save.
- **Pictures.** The API no longer serves an earlier run's pictures. They looked current while every new
  look was failing.

## Recovery route (2026-12-06)

`home` was blocked from a stretched-out pose: shoulder forward at 91°, elbow folded back, tool 37.8 cm
out and 9.6 cm up. Straight to `ready`, joint 2 would turn 121° and the tool would swing 42.5 cm out
of the 40 cm sphere. Going to `ready` first, the old fallback, was blocked the same way.
- **Route.** `SafeArm.plan_route` follows the tool's straight line to the `ready` tool point. Damped
  least squares keeps the tool on that line, while the null space pulls the joints toward `ready`. A
  binary search then cuts that fine path into the fewest straight joint moves that each pass the checks.
  From that pose: 2 moves, the tool 39.1 → 37.5 → 34.5 cm from the centre.
- **Waypoint rules.** Waypoints skip the target box and sphere checks. A joint already inside its 5°
  limit margin may stay there if it moves no closer to the limit. Every path rule still holds, and the
  last move gets the full check.
- **Where it is used.** `move_to(..., recover=True)` tries the move; if it is blocked by anything but
  the target itself, it routes to `ready` and tries again. `go_home`, the view pose (looks, scans) and
  `arm-goto` use it. `arm-goto ready` routes directly.
- **One confirmation.** The route is printed and confirmed once. Each move is still checked, recorded
  and health-checked, and the first one that fails stops the route.
- **Jaw clearance.** The two jaw links' URDF frames are their CAD origins, 41–43 cm from the jaws. The
  table check measured those frames, so at that pose a jaw read 8.7 cm *under* the table. It now
  measures each jaw at its centre of mass (`RobotModel.body_points`). This was probably also the
  "jaw −5.6 cm" block seen earlier on 2026-12-06.

## Objects not stored on elrobot-7v4, and the depth correction (2026-12-06)

- **Ball "not stored".** A red ball at 0.97 was not stored, nor was anything else. Object points must
  lie between 5 mm above the local table and 1 cm below the jaw tips, the cap that keeps the jaws out.
  The arm model put the jaw tips at z −0.6 cm (joints [2, −83.5, 81.4, 26.3, −23.8, 12.7, 21.9]), so the
  cap sat at −1.6 cm. The local table is clamped to within ±1.5 cm of z = 0, so the window was empty.
  - The cap now steps aside by itself when the model puts the jaws under 3 cm (`scene.jaw_cap`).
  - It can be switched off with `detect.cap_below_jaws`, and it is off for elrobot-7v4.
  - A detection that is not stored now says why: pixels without depth, under the self mask, too low,
    or above the cap.
- **This robot's arm model is still off.** `calib/elrobot-7v4/hand_eye.npz` and `self_mask.npz` are the
  old robot's (Dec 5), and the hand is mounted 90° off on joint 5. Object positions on this robot are
  not to be trusted until the joint-5 offset is in and its hand-eye and self mask are redone.
- **Depth correction (optional).** `depth-calib-capture` (:8073) and `depth-calib-solve` fit a correction
  from board views: true disparity = scale × measured + a cubic in the pixel position. It goes to
  `<calib_dir>/depth_correction.npz`, and every depth map then uses it.
  - It is ignored if the stereo calibration or the depth net changes, and `depth.correction: false`
    switches it off.
  - Solve reports the corner depth error without it, with it, and on views left out of the fit. It is
    not saved when it does not beat raw depth on the held-out views.
  - The fitted offset is held to the range seen at the corners, so it cannot run away outside them.
  - On synthetic views with a known warp and a 0.97 scale: median |error| 3.2 mm → 0.11 mm
    (0.14 mm held out).

## No reach limit, no dropped small objects, table from the depth (2026-12-06)

- **No reach limit in the picker.** `plan_grasp` refused a ball 19 cm out as beyond "reach 9-16 cm",
  a band from the old robot's IK scan that ignored `station.yaml`'s work area. The check is gone from
  `plan_grasp`, `find_and_refine`, the find_objects hints and the touch prompt. What can be reached is
  now decided only by the IK, the safety layer and the Station's work area at the moment of the move.
- **Small objects are never dropped.** Before, an object whose depth points all lay within 5 mm of the
  table (a coin, a flat sticker, or anything the pose error put "into" the table) gave no object.
  - Now `localize` lays such a detection on the table where its box is (from its depth points, or the
    box's rays when there are too few), stores it with `flat=True`, and says "height not measured".
  - `plan_grasp` no longer refuses low objects; their grasp goes to the lowest safe tip height
    (`grasp.min_tip_z_m`).
  - The only drop left: more than 60 % of the box is the gripper itself (under the self mask or above
    the jaw cap).
  - Boxes larger than `detect.max_box_frac` of the image are still dropped earlier, as "too big".
- **Table plane from the depth.** On elrobot-7v4 the camera pose (arm model × the old hand-eye) put the
  table tilted and centimetres off z = 0, so heights were wrong and objects read as sunk.
  - Every look now fits the table in the depth (`perception/table.py`). It uses RANSAC over
    near-horizontal planes, leaving out the detections and the self mask.
  - It then corrects the camera pose with the smallest turn and lift that put that plane at z = 0, level.
  - The look prints the tilt and offset it found and whether it was used. Config `table:` sets
    `align`, `min_inlier_frac` 0.25, `max_tilt_deg` 20 and `max_shift_m` 0.08. A fit beyond those is
    not used.
  - Tests: a pose 4–6° and 1–3 cm off is brought back to under 0.3° and 1.5 mm. Heights come out within
    4 mm, including through `Scene.observe`.
  - This fixes heights and tilt, not x/y: an x/y error from the wrong hand-eye remains until it is
    redone.
- **Measured on elrobot-7v4 (2026-12-06, live frame).** The depth alone puts the camera 28.6 cm above
  the table, looking 39° from straight down. The arm model with the old hand-eye says 21.8 cm and 23°,
  so the pose is off by 18.7° and 6.8 cm.
  - The first version refused this correction: the plane's centre, 30 cm out, sat 13 cm below z = 0,
    past the 8 cm limit. So looks used the raw pose: a cup "115 cm out", boxes floating in Rerun.
  - The turn is now about the camera, keeping its x/y; the first version turned about the table and
    moved the camera 8–10 cm sideways. Limits are now 30° and 12 cm of camera height.
  - Rerun boxes are now drawn from the table under the object up to its top, not from z = 0.
  - **Not the lenses:** over the whole ~90 × 90 cm of visible table the depth bends 23 mm, within 1–2 mm
    near the image centre and −5 mm at the edges. `depth-calib-*` can take that out if wanted.
  - The real fix is the arm model: the joint-5 mount offset, then this robot's own hand-eye and self mask.

Tests: 168 passing (robot-pick); arm API 145 passing, plus the one timing test that already failed.
