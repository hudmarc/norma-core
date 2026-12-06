# Credits: what we reused, what it does, where it's from

Gentle harvest, KA:IGNITE Track 1. Branch `claude-work-latest` of the team's norma-core fork
(origin `github.com/hudmarc/norma-core`). Versions come from `uv.lock`. Where the lock lists two versions, both are
given.

## Models

| Model | Used for | Source |
|---|---|---|
| **Grounding DINO** (IDEA Research), checkpoint `IDEA-Research/grounding-dino-tiny` | Zero-shot detection from text prompts ("strawberry", "cup", ...): the demo's detector (`detect.backend: grounding_dino`). About 3.5-4.0 s per image on the laptop CPU | https://github.com/IDEA-Research/GroundingDINO, https://huggingface.co/IDEA-Research/grounding-dino-tiny |
| **CREStereo** (Li et al., CVPR 2022), ONNX export from the PINTO model zoo `284_CREStereo` (Apache-2.0, per `perception/depth.py`) | Stereo depth from the two gripper cameras: "combined" export, 5 iterations, 240x320 input, about 0.7-0.9 s per pair | https://github.com/megvii-research/CREStereo, https://github.com/PINTO0309/PINTO_model_zoo |
| **YOLO-World** (`yolov8s-worldv2.pt`, through Ultralytics) with the **CLIP** text encoder (Ultralytics fork, pinned commit) | **Tried, not used for the demo.** On the close top-down view it missed a white tube that Grounding DINO found (0.05 vs 0.42) | https://github.com/AILab-CVC/YOLO-World, https://docs.ultralytics.com/models/yolo-world/, https://github.com/ultralytics/CLIP |
| **HITNet** (Tankovich et al., CVPR 2021), PINTO model zoo `142_HITNET` | Alternative depth backend in the code. **Not used** (`depth.model: crestereo`) | https://github.com/PINTO0309/PINTO_model_zoo |
| **Claude** via the Anthropic API (`anthropic` SDK; config default `claude-sonnet-5-5`) | The `agent` command and the chat on the Robot Pick page. **Not in the `task` run** shown in the demo | https://github.com/anthropics/anthropic-sdk-python |

## Libraries

**Perception and app (`software/station/examples/robot-pick`)**

| Library | Version (lock) | Used for | Link |
|---|---|---|---|
| PyTorch, torchvision | 2.2.2, 0.17.2 | Runs Grounding DINO (and YOLO-World) | https://pytorch.org |
| Hugging Face transformers | 4.46.3 | Loads and runs Grounding DINO | https://github.com/huggingface/transformers |
| ONNX Runtime | 1.23.2 / 1.32.0 | Runs CREStereo | https://onnxruntime.ai |
| OpenCV (`opencv-python-headless`) | 4.11.0.86 | Webcam capture (AVFoundation), stereo calibration and rectification, ChArUco board detection (stereo and hand-eye calibration), image processing | https://opencv.org |
| Rerun (`rerun-sdk`) | 0.23.1 / 0.45.0 | Live 3D view: field map, depth, detector boxes, arm twin, planned paths | https://rerun.io |
| Ultralytics | 8.3.253 | YOLO-World backend (tried) | https://github.com/ultralytics/ultralytics |
| NumPy, PyYAML | 1.26.4, 6.0.4 | Maths, config | https://numpy.org, https://pyyaml.org |
| Python standard library: `sqlite3`, `http.server` | n/a | Object memory DB; robot-pick's own HTTP API (no FastAPI here) | https://docs.python.org/3/ |

**Arm API (`software/station/examples/elrobot-ik-api`)**

| Library | Version (lock) | Used for | Link |
|---|---|---|---|
| **placo** (Rhoban) | 0.10.1 | Inverse kinematics (QP solver), collision checks against the ElRobot URDF | https://github.com/Rhoban/placo |
| **Pinocchio** (`pin`), **Coal** (ex hpp-fcl), eigenpy | 3.8.0, 3.0.2, 3.12.0 | Come in through placo: rigid-body kinematics and mesh collision | https://github.com/stack-of-tasks/pinocchio, https://github.com/coal-library/coal |
| **FastAPI**, Uvicorn, Pydantic | 0.143.2, 0.54.0, 2.14.1 | The arm's HTTP API (`/arms/{id}/move-to`, `/goals`, gripper with `max_load_pct`, ...) | https://fastapi.tiangolo.com |
| websockets, protobuf | 17.2, 7.36.2 | Talking to the NormaCore station (normfs queues) | https://github.com/python-websockets/websockets, https://protobuf.dev |
| MCP Python SDK (`mcp`) | 2.3.0 | MCP interface of the upstream arm API (not used in the demo) | https://github.com/modelcontextprotocol/python-sdk |
| PyAV, Pillow | 19.0.1, 12.3.0 | PyAV decodes the station's camera streams in the arm API. Pillow is used in tests. Neither is on the demo's perception path: robot-pick opens the webcams directly with OpenCV | https://github.com/PyAV-Org/PyAV, https://python-pillow.org |

**Tooling:** uv (environments, `uv run`), pytest and ruff (tests and lint). https://github.com/astral-sh/uv

## Code bases

| Code | Who | What we used it for |
|---|---|---|
| **NormaCore station** (`software/station`: ST3215 bus driver, normfs queues, web viewer, motor mirroring) | NormaCore, MIT (`LICENSE`) | Runs the servo bus at 50 Hz and serves telemetry and commands. The team added an opt-in voltage-flag patch (`ST3215_IGNORE_VOLTAGE_ERROR`, 225d2d0). The team also found the stop-mirror torque-off race, fixed on the arm API side (0ceb9db). https://github.com/norma-core/norma-core, https://normacore.dev |
| **elrobot-ik-api** | Upstream NormaCore ("HTTP + MCP inverse kinematics for ElRobot (#178)", 2026-10-20). The team extended it on 12-06 | IK and collision checks. Team additions today: synchronized execution, hold-before-energize (target := present), torque read back on all 8 motors, status register 0x41 fix, `POST /arms/{id}/goals` for blended motion, per-command gripper torque limit `max_load_pct`, swept-path clearance |
| **ElRobot URDF** (`hardware/elrobot/simulation`) | NormaCore | Kinematic and collision model for IK and the twin |
| **robot-pick** (`software/station/examples/robot-pick`) | Team-written, started 2026-12-05 | Cameras, depth, detection, object memory, grasp planning, twin check, scan, task runner |
| **tools/motion**, `docs/motion` | Team-written, 2026-12-06 | Telemetry logger and stop-rule watchdog, agent pause, reach scan, fault analysis |
| Station viewer Robot Pick page | Team (frontend) on the NormaCore viewer | Web UI with chat and STOP (not needed for the `task` run) |

## Hardware

- **NormaCore ElRobot** arms (7+1 DOF, 3D-printed; hardware Apache-2.0 per `hardware/elrobot/LICENSE`). The
  **follower** (bus `5B8E113005`) does the demo. The **leader**, rebuilt into a second arm: no commit, config or
  code on this branch mentions a second arm, and `robot-pick` drives only the follower bus. The rebuild's status is
  **unknown** and it is **not used by the demo code**.
- **Feetech ST3215** serial bus servos x8 (J1-J7 and gripper), 4096 steps/rev, 1 Mbaud. Freeze sets P/I/D 16/0/0
  (P-only).
- **Parallel-jaw gripper** (NormaCore `hardware/pgripper`). The team's Fin Ray TPU fingers
  (`hardware/pgripper/finray`, committed 2026-12-05): **unknown** whether they are mounted for the demo.
- **Two separate USB webcams** on the gripper, used as a stereo pair: 1920x1080, baseline 69.7 mm in the 12-05
  calibration, recalibrated 12-06 04:07. Make and model: **unknown** (not recorded in the repo).
- **12 V mains adapter**, about 4 A, feeding all 8 servos.
- Printed **ChArUco board**: 9x6 squares, 28 mm, DICT_5X5_100, for stereo and hand-eye calibration.
- A **Mac laptop** runs the station, the arm API, perception and planning.

## AI assistance

- **Claude Code** (Anthropic), model **Claude Opus 5.5**. 102 of the 109 commits on `claude-work-latest` dated
  2026-12-06 (up to 09:19) carry a `Co-Authored-By: Claude Opus 5.5` trailer. Parallel sub-agents in git
  worktrees built and tested parts of the motion stack (merged 04:26). The team set the operating rules (recorded
  as "operator" notes in config and commit messages), approved autonomous real runs (a standing approval at 04:55,
  per `tools/motion/train_grasp.py`), positioned the fruit and cup, and judged the results.
  https://claude.com/claude-code
- These demo documents were also drafted with Claude Code from the repo, git log and run logs.
