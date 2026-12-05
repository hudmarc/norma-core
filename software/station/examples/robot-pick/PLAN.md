# PLAN: Language-driven zero-shot pick with NormaCore ElRobot

TIME_BUDGET: 4 working hours (edit me; if shorter, cut from the CUT LIST in section 8, bottom first)
TEAM TRACKS: A = arm control/kinematics/planning, B = perception/calibration/object DB, C = LLM agent/temporal logic/viz.
If solo, do phases in numeric order.

## 1. Goal / demo definition
User types or says "Grab the red strawberry". The system:
1. Looks up the strawberry in a temporal object database (workspace only, no room mapping).
2. Decides whether it is currently present, remembered (occluded/stale), or gone.
3. If not confidently present, moves the arm out of view and re-observes.
4. Plans a collision-free path that avoids other objects, with a controlled hand orientation
   (top-down approach), using a minimal set of waypoints turned into a smooth C2 curve.
5. Executes, grasps, lifts.
Everything is ZERO-SHOT: no training, no fine-tuning, no demonstrations. Pretrained models only.

## 2. Hardware / known facts
- Arm: NormaCore ElRobot, 3D-printed, 7+1 DoF (7 joints + parallel-jaw gripper), hobby bus servos
  driven through a Waveshare servo controller. A URDF for ElRobot exists in the norma-core repo
  (github.com/robomotic/norma-core, hardware/elrobot/). NormaCore "Station" (software/station) is a
  single-binary robotics platform with web UI for control/inference/data collection.
- The arm has NO onboard compute for ML. All models run on a host GPU machine.
- Stereo cameras + an existing deep-learning stereo-depth model (we own this; wrap it, do not rewrite it).
- Hobby servos: expect cm-level error, backlash, flex. Design for visual correction near the target.
- Explicitly OUT OF SCOPE: ROS/ROS 2, MoveIt, ros2_control, SLAM, room-scale mapping, SmolVLA or any
  training. Pure Python.

## 3. Ground rules for Claude Code
- SAFETY FIRST. All motion goes through ONE safety layer (arm/safety.py): joint limits from URDF minus
  5 deg margin, speed cap (start at 20% max), table-plane and workspace-box limits, per-tick tracking-error
  abort, torque/current limits on servos if the driver supports it, a keyboard E-stop (press SPACE = hold
  position and disable torque). Never bypass it.
- Everything runs in SIM (PyBullet or MuJoCo digital twin from the URDF) before touching hardware.
  Real-arm motion requires --real flag AND an interactive confirmation that prints max per-joint delta,
  duration, and min clearance. Add --auto only after phase P5 passes.
- LLM never outputs coordinates or joint angles. It selects object IDs and discrete options.
  Geometry is computed by code.
- Keep it simple: numpy + a few libraries. No frameworks, no async unless needed. Pin dependency versions.
- Unit-test pure math (spline fitting, shortcutting, rigid transform fit, status logic) with synthetic data.
- Commit after every working milestone. Write docs/STATUS.md at the end of each phase: what works,
  what's hacked, what's next.
- Visualization: use rerun-sdk (point cloud, arm pose, objects, planned path). Debugging without it is slow.

## 4. Repo layout
  robot_pick/
    arm/        driver.py (ArmInterface), safety.py, sim.py (twin), calibrate_joints.py
    kin/        urdf_model.py (FK/IK/collision spheres), ik.py
    perception/ camera.py, depth.py (wrapper), cloud.py, detect.py (open-vocab det + seg), embed.py,
                hand_eye.py, visibility.py
    memory/     db.py (SQLite + numpy embeddings), tracker.py (association + status logic), schema.sql
    planning/   world.py (obstacles), rrt.py (RRT-Connect), shortcut.py, spline.py, grasp.py, executor.py
    agent/      tools.py, agent.py (Claude tool-use loop), prompts.py
    app/        cli.py, viz.py
    tests/
    docs/STATUS.md
  Config in config.yaml (paths, camera intrinsics/extrinsics, speed caps, model IDs, ANTHROPIC_MODEL env var).

## 5. Phases (time-boxed; each has an ACCEPTANCE TEST; if it misses its time by >50%, apply the cut line)

### P0  (0:00-0:45) Discovery and scaffolding  [all]
Resolve these unknowns FIRST and record answers in docs/STATUS.md:
  TODO(P0-1) How does NormaCore Station expose joint control/state (Python/Go API, protobuf, socket)?
             Inspect software/station and shared/gremlin_py. If awkward, fall back to the servo SDK
             directly (find servo model: probably Feetech/STS-class on the Waveshare bus adapter; confirm).
  TODO(P0-2) Joint count, joint order, units, zero offsets, gripper command range.
  TODO(P0-3) Camera mount: fixed in the world (eye-to-base) or on the arm (eye-in-hand)? Frame rate,
             resolution, are they already rectified, do we have intrinsics/baseline?
  TODO(P0-4) Depth model: input/output format, is output metric (meters)? inference time on our GPU?
  TODO(P0-5) GPU availability and CUDA/PyTorch setup works.
Then: create repo skeleton, venv, requirements.txt, config.yaml, rerun hello-world.
Accept: all five TODOs answered; `python -m robot_pick.app.cli --help` runs.

### P1  (0:45-3:30) Arm I/O + digital twin  [A]
- ArmInterface: get_joints()->rad ndarray, command_joints(q, max_speed), stream targets at fixed rate,
  set_gripper(0..1), disable_torque(), estop(). Same interface implemented by SimArm and RealArm.
- Load ElRobot URDF into sim; FK matches the real arm visually in a 3D view after joint calibration
  (per-joint zero offset + direction sign; script to measure by jogging to known poses).
- Safety layer from section 3.
Accept: from Python, move real arm slowly between 3 named poses (home, view_pose (arm clear of
camera view), above_table); sim twin follows live joint readback; E-stop works.
Cut line: if Station API is a time sink, drive servos directly through the bus SDK.

### P2  (0:45-4:00, parallel) Cameras to point cloud  [B]
- Camera class returns (rgb_left, depth_m, K, timestamp). Depth wrapper around our stereo model.
- Metric sanity check: place a ruler/known box at 30-60 cm; depth error must be <1.5 cm after median filtering.
  Fix scale/baseline/rectification issues now, not later.
- cloud.py: depth+rgb -> colored point cloud, voxel-downsample, remove far/NaN, show in Rerun.
Accept: clean metric point cloud of the workspace at >=2 Hz.

### P3  (4:00-7:00) Calibration + object DB v1  [B]
- Camera-to-base calibration (fast path): collect >=8 point pairs. Jog gripper tip to points visible in
  the camera (ArUco marker corners or colored dots on the table), record FK tip position (base frame) and
  the 3D point (camera frame); solve rigid transform with SVD/Kabsch; report RMS error. Optionally
  refine with OpenCV hand-eye (calibrateHandEye) if time permits. If eye-in-hand, compose with FK of the
  camera mount.
- detect.py: open-vocab detection + segmentation, zero-shot. Default: Grounding DINO (HF transformers)
  for boxes from text prompts + SAM/MobileSAM/SAM2 for masks. Alternative: OWLv2 or YOLO-World + SAM.
  Run an "open prompt" list (e.g., generic object names) PLUS the user's query term, so the DB is
  populated before any query.
- Per object: mask -> point cloud (median depth, drop edge pixels), centroid, oriented bounding box,
  CLIP/SigLIP image embedding, mean HSV, short caption (optional, from a VLM call on the crop),
  all in BASE FRAME.
- memory/db.py: SQLite + numpy cosine similarity. Tables: objects, observations, (keyframe file paths).
  objects: id, label, caption, embedding, mean_hsv, position_xyz, obb, first_seen, last_seen,
  last_checked_absent, status {present, remembered, gone}, confidence, mobility_class.
  observations: append-only detections with timestamps.
Accept (TOUCH TEST): place the strawberry (or a proxy) in 5 locations; commanding the gripper tip to the
reported centroid (hover 2 cm above) lands within 2 cm each time. If error is systematic, fix calibration
before moving on; this is the #1 failure point of the whole project.

### P4  (3:30-9:00, starts after P1) Planner  [A]
Plan in JOINT space; orientation is handled by IK goals and a straight-line final approach.
- world.py: obstacle model from the point cloud: voxel grid or small spheres; table plane as an obstacle;
  SELF-FILTER the arm out of the cloud using URDF + joint state (render link spheres/capsules and delete
  points inside, with margin); exclude the TARGET object's points from obstacles for the final approach
  only, keep neighbors. Inflate obstacles 1-2 cm.
- Collision check: robot as spheres/capsules along links vs obstacle voxels (numpy/KD-tree; PyBullet
  closest-points is fine for sim-only scenes).
- IK: numerical IK (PyBullet calculateInverseKinematics with null-space/rest pose, or damped least
  squares) for 6D pose; try multiple seeds and yaw values; reject if limits or collision violated.
  The arm is redundant (7 DoF): prefer solutions near the current joints.
- rrt.py: RRT-Connect in joint space; goal = IK solution(s) for the pre-grasp pose.
- shortcut.py: greedy shortcutting -> minimal waypoints (largest j such that segment i->j is collision-free).
- spline.py: fit CubicSpline (C2) with chord-length parameterization through the waypoints and clamped
  (zero) end velocities; option for quintic B-spline (scipy make_interp_spline k=5) if C3/continuous jerk
  is wanted. NOTE: Bezier does not interpolate control points; do not use it for through-waypoint paths.
  DENSE CHECK: sample spline every ~10-20 ms, check collisions + joint limits; if it fails, insert a
  waypoint at the midpoint of the offending segment and refit (max N iterations, else fall back).
- Time parameterization: scale along the spline to respect per-joint max velocity/acceleration
  (simple uniform scaling or Ruckig if installed).
- Output: Trajectory(t[], q[], waypoints[]) plus preview in Rerun.
Accept (SIM FIRST): with a synthetic box between start and goal, plan+smooth in <5 s, zero collisions on
dense check, waypoint count reported, joint limits respected; unit tests for shortcut and spline.
Cut line: if RRT is unreliable, use the fallback "lift-over" planner (section 8).

### P5  (9:00-12:00) Grasp + execution on hardware  [A+B]
- grasp.py (heuristic, no model): from target point cloud, PCA -> minor axis; top-down approach vector;
  gripper yaw aligned to minor axis (try both +/-90 deg, pick the reachable one); grasp point at
  object top center minus a small depth offset (tunable per object class: delicate = shallower/slower).
  Pre-grasp = grasp + 0.10 m along the negative approach axis; lift = grasp + 0.12 m up.
- Motion = 3 segments: (1) current -> pre-grasp via planner, (2) pre-grasp -> grasp as straight Cartesian
  line with FIXED orientation (IK-stepped), (3) close gripper, straight retreat to lift.
- executor.py: stream spline samples at 30-50 Hz via ArmInterface; read back joints each tick; abort and
  hold if tracking error > threshold or safety triggers.
- VISUAL REFINEMENT: at pre-grasp, re-detect the target and re-solve the grasp pose; correct before descending.
Accept: with NO obstacles, pick the strawberry (or proxy) 3 of 5 times from different positions.
Cut line: if orientation-constrained approach is unreliable, use a pure vertical descent with fixed yaw.

### P6  (4:00 start with mocks; real wiring 12:00-15:00) LLM agent + temporal logic  [C]
- Build tools against MOCK implementations early so C is not blocked:
    find_objects(query: str, statuses=["present","remembered"], k=5) -> list[{id,label,caption,status,
        age_s,confidence,position_hint(words only: "left/near/far"), color}]
    refresh_view(region=None) -> moves arm to view_pose, re-observes, updates DB, returns changes
    plan_grasp(object_id, approach="top_down", speed="slow"|"normal", grip="gentle"|"normal")
        -> {plan_id, ok, reason, n_waypoints, min_clearance_cm, duration_s}
    execute(plan_id) -> {ok, result}; place(target_description) optional.
    describe_scene() -> short text of what is present
- agent.py: Anthropic API tool-use loop; model from env var ANTHROPIC_MODEL (default claude-sonnet-5-5).
  System prompt rules: always call find_objects first; if status != present or confidence low, call
  refresh_view before planning; if 2+ plausible candidates, ask which one; never invent coordinates;
  if plan_grasp fails, report why and try one alternative (e.g., different approach) before giving up.
- Optional VLM verification: before executing, send the object crop + "Is this a red strawberry?" to the
  model; abort on "no".
- Temporal logic (memory/tracker.py + perception/visibility.py), run each full-view observation cycle:
    * Associate detections to objects: Hungarian matching on 3D centroid distance + embedding cosine +
      label/HSV agreement; unmatched detections create new objects.
    * Matched -> status=present, update last_seen, running-mean embedding, position.
    * Unmatched existing object: project its centroid into the camera. If the pixel is inside the image,
      NOT covered by the arm (arm silhouette from sim link spheres) or another object's mask, and measured
      depth >= expected depth - tolerance -> the spot was observed empty: status=gone, last_checked_absent=now.
      Otherwise (occluded/out of view) -> status=remembered; confidence decays as exp(-dt/tau_class).
    * Only apply absence updates on cycles flagged full_view (arm in view_pose, not in frame).
Accept (scripted dialogues): (a) "grab the red strawberry" with strawberry visible -> executes;
(b) strawberry hidden behind the arm/box -> agent calls refresh_view first; (c) strawberry removed ->
agent reports it is gone, does not move; (d) two strawberries -> agent asks which.

### P7  (15:00-17:00) Integration with obstacles + tuning  [all]
Add 1-2 obstacle objects between start and strawberry; confirm path goes around them; tune inflation
margin, speeds, grip depth. Run the full demo script 10 times; log successes/failures in docs/STATUS.md.

### P8  (17:00-18:00) Buffer, recording, README  [all]
Record a clean demo video; README with how to run (`python -m robot_pick.app.cli --real`); known limits.

## 6. Core data contracts (keep these stable so tracks can work in parallel)
- Frames: BASE frame (arm base, meters, +Z up) is the world frame. All DB positions are in BASE.
- Detection: {label, score, mask, bbox, points_base(Nx3), centroid, obb, clip_emb, hsv_mean, t}
- Object: see schema in P3.
- Trajectory: {t: (T,), q: (T,J), waypoints: (W,J), meta{min_clearance, max_dev}}
- ArmInterface: identical for SimArm and RealArm; planners/agent never import hardware drivers directly.

## 7. Risk list (check these early)
1. Calibration/touch-test error (P3): biggest risk. Spend time here rather than on fancy planning.
2. Depth scale/rectification errors (P2).
3. Servo backlash/flex: mitigated by visual refinement at pre-grasp and low speeds.
4. CLIP is weak on color words: always combine with HSV stats and optional VLM crop check.
5. Arm self-collision/self-occlusion in the point cloud: self-filter + view_pose for observation.
6. Spline passes through collisions: dense check + waypoint insertion loop.
7. LLM latency: cache the DB listing in the prompt; keep tool outputs short.

## 8. Fallbacks and CUT LIST (cut from the bottom of the list first when time is short)
FALLBACK PLANNER ("lift-over"): lift straight up to a safe height above all obstacles -> translate above
the target in Cartesian space -> descend vertically. Collision-safe if everything else is lower than the
lift height. Use it whenever RRT fails or time runs out.
CUT LIST, in order of what to drop LAST first (top = keep longest):
  1. Keep: P1, P2, P3 (touch test), basic pick with fallback planner, LLM find_objects + execute.
  2. Keep if possible: RRT-Connect + shortcut + C2 spline with dense check (the "waypoints" story).
  3. Drop early: present/remembered/gone logic beyond a simple last_seen age + refresh_view.
  4. Drop earlier: VLM crop verification, quintic C3 spline, Ruckig, caption generation.
  5. Drop first: hand-eye refinement, voice input, fancy UI, cuRobo/pretrained grasp nets.

## 9. Demo script (rehearse this)
 a) Table: red strawberry, a green distractor, a block obstacle between the arm and the strawberry.
 b) "Grab the red strawberry" -> agent finds it, plans around the block, picks, lifts. Rerun shows the
    waypoints and the smoothed curve.
 c) Put the strawberry back, then hide it behind the block. "Grab the red strawberry" -> agent says it is
    remembered, calls refresh_view, finds/doesn't find it, responds accordingly.
 d) Remove the strawberry. Ask again -> "it's gone".

## 10. How Claude Code should work
- First message to you will be: "Read PLAN.md. Do P0 only. Report answers to TODO(P0-1..5) and stop."
- After each phase: run the acceptance test (sim first), update docs/STATUS.md, commit, then STOP and
  summarize results + any deviations before starting the next phase.
- Ask me before: moving the real arm, changing frame conventions, adding a heavy dependency, or cutting scope.
- Prefer boring, debuggable code. Print numbers (errors in cm, timings in ms) rather than claiming success.
