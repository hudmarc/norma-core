# Motion-planning log (ElRobot / norma-core)

- Start: **2026-12-06 01:47:54 CET**
- Code freeze: **2026-12-06 11:47 CET**
- Demo: **2026-12-06 13:47 CET**

Labels: **offline** = no hardware; **physical** = on the arm.

## Setup facts (Phase 0)

- Shared branch: `main` (origin/HEAD). Work branch: `claude-work-latest` (= origin/robot-pick 306f69d at start).
- Runtime install (wiki): `~/Documents/My Projects/Hardware Hackathon/norma-core` (branch robot-pick, same commit).
- Arm: ElRobot follower, ST3215 bus serial `5B8E113005` on `/dev/cu.usbmodem5B8E1130051`, 1 000 000 baud
  (`drivers/st3215/src/protocol/packet.rs` SUPPORTED_BAUD_RATES[0]). Servos Feetech ST3215, IDs 1-7 = joints
  J1-J7 (`rev_motor_01..07`), 8 = gripper (`elrobot_ik/station/arms.py`). 4096 steps/rev.
- Station must run with `--web 127.0.0.1:8889 --tcp 127.0.0.1:8888` from `software/station/bin/station`
  (`./setup-robot.sh start` does it). Repo for runtime and edits: `~/Documents/Hardware Hackathon/norma-core`.
- Status register is **0x41** (`drivers/st3215/src/protocol/memory.rs:92`). elrobot-ik `station/registers.py`
  reads 0x40 (async-write flag): the arm API does not see protection trips. Fix pending approval (Marc's file).
- ChArUco board: 9 x 6 squares, 28 mm, marker 21 mm, DICT_5X5_100 (config `hand_eye_board`); used by
  `perception/hand_eye.py`, which solves T_tool_cam and T_base_board together (board origin not used elsewhere).

## Entries

### 02:14 physical (read-only) - station bring-up and servo baseline at rest
- Ran: station from the wiki install, then `elrobot_monitor.py snapshot`, EEPROM read (`eeprom_limits.py`).
- Found: wiki step 10 starts the station without `--web`: no port 8889, so arm API / doctor / browser cannot
  connect. Restarted with `--web 127.0.0.1:8889 --tcp 127.0.0.1:8888`.
- Found: `station_data` at the install is new (created 02:02, 62 MB): no frozen arcs, so every motor has
  range_min == range_max and the normvla recorder logs `Skip: invalid_range` every 100 ms.
- Baseline (arm limp, J1-J7 torque off, gripper torque on): 8/8 motors at 50 Hz, 12.3-12.5 V, 29-31 C,
  status 0x41 = 0 on all. EEPROM: max V 14.0, min V 4.0, max temp 70 C, max torque 500, unload cond 0x0C,
  protection torque 20 %, protection time 200 (x10 ms = 2.0 s), overload torque 25 %.
- Servo offsets now: J1 -1271, J2 -1070, J3 +620, J4 -1274, J5 +496, J6 -1179, J7 +529, G +1361
  (12-05 03:57 Mac calibration: J1 -1261, J2 -1071, G +1360, rest identical): Marc's later correction moved J1.
- Outcome: calibration had to be redone here (see 02:51).
- Logs: `~/normacore-station/logs/station-robotpick-20261206-*.log`.

### 02:51 physical - hand calibration + Freeze (by Hirad)
- Frozen arcs J1-J7 within 1-5 deg of URDF spans; gripper 137.5 vs 126.2 (real stroke). Freeze presets read back
  (P/I/D 16/0/0, max torque 500, protection current 500, overload 25, lock 1), max voltage 14.0 V.
- COMMS EVIDENCE: the Freeze logged 138 bus errors (EEPROM write timeouts, "Invalid data length for status
  response", RAM writes failing after 5 retries on motors 1-2) - log `~/.norma-core/logs/station-20261206-023851.log`.
- Driver patch ST3215_IGNORE_VOLTAGE_ERROR (opt-in) committed as 225d2d0 (cherry-pick of 905ab61, driver only).
  Merged origin/robot-pick 0231c10 (Marc, 02:46: safety.py work area, new arm/work_area.py) as 396ec4d.

## Phase 0 map (offline)
- Target pose -> servo: robot-pick `SafeArm.move_to` (arm/safety.py: workspace box, work-area sphere, joint margin,
  link-ORIGIN clearance on 24 samples, health before/after) -> `RealArm.execute` (arm/driver.py) -> HTTP
  `POST /arms/{id}/move-to` (elrobot-ik) -> `IKSolver.solve_pose` (kinematics/ik.py: placo QP, 11 seeds, nearest)
  -> `_validate_solution` (limits, collision at target, `_check_path`: straight joint path, 5 deg, <= 10 samples,
  contact-only) -> `_execute` (service.py: mirroring stop; ONE speed+accel+torque-on pack; goal pack; settle
  polling; up to 2 nudges) -> station `commands` queue -> st3215 driver sync_write.
- TCP = closed-jaw tip edge (model.py TCP_OFFSET). Table = box top z=0. No camera bodies known in the model.
- Every path that writes torque/goals: elrobot-ik `_execute`, `set_gripper` (+ torque limit), `set_torque`,
  `hold` (goal := present); robot-pick SafeArm 't' key (torque off), `serve --auto` (no confirmations);
  station viewer BusCard / St3215BusCalibrationPage (torque, Reset = factory reset, Freeze, Auto Calibrate);
  voice-pick actions_server (move-to/gripper via the arm API); delicate-ai app (stopped 02:10); leader mirroring.
- MEASURED 03:10: a goal write (0x2A) switches torque ON on these servos.

## Ranked suspects (Phase 0, updated with 03:05-03:12 evidence)
- Collapse: (1) torque-on with STALE goal registers - all goals read 0 after the Freeze (up to 179 deg from
  present); `_execute` sends torque-on before the goal pack, so any delay/loss of the goal pack drives joints
  toward 0 -> jump, overload, "collapse"; (2) overload protection (25 % for 2 s -> 20 % output), invisible to the
  API because registers.py reads status at 0x40 instead of 0x41; (3) bus integrity at the wrist end (138 errors in
  the Freeze; isolated V/T outliers on J6-J8); (4) supply sag on the single 12 V source (not yet loaded-tested);
  (5) other writers (viewer buttons, voice-pick, serve --auto); (6) IK branch flips under load.
- Jaws on the table: (1) unmodelled sag: 12-05 touch-off found tips 8.8-10.8 mm below FK; (2) unsynchronized
  joints: executed path != the checked straight joint path; (3) robot-pick checks link origins only, the API
  checks contact only (no margin), sparse samples; (4) cameras not in the collision model.
- Jerky/flips: (1) single-goal moves at one speed for all joints; (2) nudge re-commands; (3) stale-goal jumps;
  (4) IK nearest-solution rejected by the collision filter -> another branch accepted (120 deg allowed).

### 03:05 physical (read-only) - baseline at rest, 60 s - `logs/motion/20261206-030531.jsonl`
- Arm limp at rest; per-motor samples exactly 50 Hz; station frame gaps max 28 ms, p99 18 ms (100 ms comm
  threshold is usable).
- Isolated outliers in voltage/temperature registers (0x3E/0x3F) rising along the chain: J1-J3 0 %, J4-J5 0.1 %,
  J6 0.3 %, J7 0.5-0.9 %, gripper 0.6-1.0 % of samples (e.g. 10.4 V, 46 C between steady 12.3 V / 32 C).
  Position/status/torque bytes clean. Watchdog rules therefore need 3 consecutive distinct samples (60 ms).
- All 8 goal registers = 0 (stale since the Freeze).

### 03:10 physical (no motion) - goal := present on all motors
- Goal write switched torque ON on all 8 (nothing moved, loads 0.0 %); torque switched back OFF at rest.
  Goals now = present. `scripts/robot_setup_helper.py goal-to-present` now restores the torque state itself.

### 03:13 offline - Phase 1 stage P1-a dry run (twin, solve-only) - 12 moves pass the checks
- rest -> ready: J4 97.4 deg, ~3.7 s at 300 steps/s, min clearance 8.4 cm (link origins); ready <-> home:
  J6 88.8 deg, ~3.4 s, min clearance 6.0 cm (tcp). Return to rest is refused by the API (rest is in model
  self-contact): the stage ends holding at home. `above_table` is blocked with this calibration (J6 margin).

### 03:20 decisions (Hirad, Marc)
- Marc confirmed: the motion code in robot-pick and elrobot-ik-api is ours; A's and B's work may be merged there.
- Marc's work-area API change only exposes the work area to the frontend: keep that endpoint and its response
  unchanged. `robot_pick/arm/work_area.py` is the single source of truth for workspace bounds in the collision
  checks (no second copy); any change to it goes to Hirad first. Passed to subagents A and B.
- The 12 V source is a mains adapter of about 4 A for all 8 servos: voltage sag under load = the adapter's current
  limit (Phase 1 hypothesis 1 is read that way).
- P1-a not yet approved: nothing moved.

### 03:29 offline - P1-a redesigned for the 12 cm rule (tools/motion/lowest_point.py, collision meshes)
- Rest -> ready in ONE move: straight joint path stays >= 6.6 cm, but the EXECUTED path (one speed for all joints)
  dips Gripper_Jaw_01 to 1.7 cm: mechanism for "jaws hit the table". Raising J2 first: jaws at -3 to -8 cm (through
  the table). Shoulder bracket Joint_02_1 sits at 8.0-8.6 cm in every pose (pivot): excluded from the 12 cm rule.
- Plan: energize in place (HOLD), leave rest along the straight path in 14 steps (8 %, then 5 % steps, then 10 %):
  lowest point rises 6.6 -> 13.3 cm, gripper 8.4 cm at rest, max 2 mm dip in step 1, >= 12 cm from step 6;
  cycles tall/ready (gripper 17-18 cm, cameras >= 23 cm); `up` dropped (outside the workspace box).

### 03:42 physical - P1-a attempt 1 - `logs/motion/20261206-p1a.jsonl` - STOPPED (torque loss, gripper)
- Offsets after Hirad's power cycle = post-Freeze snapshot (02:52): pass. Energize HOLD: all 8 on, 0.0 deg moved.
- Move 1 (8 %, J4 7.8 deg) reached; SafeArm health then: motor 8 torque OFF -> stop, no retry.
- ROOT CAUSE (command log): every arm-API motion/HOLD/torque-on starts with `mirroring_stop_command`; the station's
  stop handler (drivers/motors-mirroring/src/inference/mod.rs:116-132, `stop()`) frees the bus: `Torque(0)` to
  EVERY motor, from a tokio task that first re-reads station state, so it can land before OR after the API's own
  torque-on/goals. Logged: mirroring cmd -> sync_write 0x28=0 (all 8) -> 0x28=1 (motors 1-7 only) -> speed, accel,
  goals; the gripper stayed off. If the torque-off lands after the torque-on, the whole arm goes limp at the start
  of a move = random collapse (Marc's notes: "torque read off after the tour"). The watchdog saw the command and
  correctly did not call it a collapse.
- Also: after the move the API nudged J4 to a goal 40 steps past its stalled position -> 17.2 % holding load.
- Fixes (elrobot-ik service.py, 141 tests pass): `_release_mirroring` sends the stop only when the station has
  >= 2 buses (a leader); HOLD skips motors with an invalid snapshot (empty data decodes as position 0).

### 03:45 physical (no motion) - fix verified
- HOLD after the restart: only `sync_write 0x2A` (goal := present) logged, no mirroring stop, no torque-off; all 8
  torque on, J4 load 17.2 % -> 2.4 %, gripper energized in place. Arm holding at the 8 % waypoint.

### 03:52 physical - P1-a rerun, 10 cycles - `logs/motion/20261206-p1a.jsonl` (stage P1-a-rerun) - PASS
- From the 8 % waypoint: energize HOLD (goal := present, all 8 on, no mirroring stop, no torque-off), 14 exit steps
  along the validated line, 10 x (tall, 10 s hold, ready, 10 s hold), end holding at tall. 35/35 moves reached,
  0 torque-off samples on any motor, 0 SafeArm faults.
- Supply under load (4 A adapter): J1-J4 never below 12.0 V (12.5 V at rest); J5-J8 minima 11.7/11.0/10.6/10.3 V
  are the known isolated V/T outliers (J2's single 83 C reading among ~46 000 samples at 29-32 C is one too).
  Hypothesis 1 (brownout) not supported at these loads.
- OVERLOAD (hypothesis 2, confirmed): J3 status 0x20 at t+209 s and t+256 s, both while HOLDING at `tall`: J3 sat
  51 steps (4.5 deg) short of a goal the API had nudged past the sag (pos 2215, goal 2164); output over 25 % (peak
  30.4 %) for 2 s -> protection limited it to 20 % (reads 20.0 %). Watchdog HOLD (goal := present) after 3 samples
  removed the extra push: load 19 % (gravity alone), status cleared in 0.1 s, torque stayed on, no sag.
  Mechanism: P-only servos hold with error = gravity/P; any goal pushed beyond that (nudges) adds force; J3's gravity
  load at `tall` (~19-20 %) is close to the 25 % trip level. Mitigation: no sag nudges on gravity-loaded joints
  (pending in the executor), watchdog HOLD as the backstop.

## Phase 1 result (physical)
- Root cause of the random collapse: the station's stop-mirror handler switches torque off on every motor of the
  bus from an async task, raced against the arm API's torque-on at the start of every move/HOLD/torque-on.
  Evidence: command log 03:42 (mirroring cmd -> 0x28=0 x8 -> 0x28=1 for 1-7 only, gripper left limp), code
  drivers/motors-mirroring/src/inference/mod.rs:116-132. Fix: no stop-mirror unless mirroring is active (03:45,
  verified: HOLD logs only the goal write). 10 collapse-scenario cycles passed with no torque loss (Hirad's criterion).
- Second mechanism: overload protection on gravity-loaded joints when goals are pushed past the sag (J3, twice);
  watchdog HOLD relieves it in < 0.1 s.

### 04:15 offline - integration (A + B + C) on `motion-integration`, fast-forwarded into claude-work-latest (f529ea0)
- B merged with Hirad's rules: stop-mirror only when the station's mirroring state lists this bus (then wait for the
  station's torque-off, 503 otherwise); after every torque-on all 8 motors read back ON before the first target
  (any 0: no target, stalled + motors named); every limp motor (also the uncommanded gripper) energized in place.
- A merged: collision-pair pruning fix (29 real pairs incl. jaw 01 vs table were dropped), IK to 0.1 mm,
  kinematics/swept.py, robot_pick/kin/clearance.py + SafeArm hook (meshes, jaws, cameras; straight + equal-speed
  paths). C merged: bench.py, stopcheck.py, synth.py, regression tests (bugs 1, 3, 4, 5 now plain tests; bug 2
  non-strict: C's simulator stalls under per-motor registers, B's shows <= 0.3 deg off the straight path).
- Tests: elrobot-ik 222 passed + 1 xfailed; robot-pick 145 passed, 2 skipped; tools/motion 54 passed.
  Arm API restarted on the merged code 04:30 (the station process is unchanged).

### 04:33 physical - hand-eye stage (look pose) - `logs/motion/20261206-p1a.jsonl` (stage HE-look)
- Hirad recalibrated stereo (04:07): rectification R1 turned 2.49 deg, rectified focal 758 -> 708 px, which makes
  hand_eye.npz (tool -> RECTIFIED left camera) stale. Carried over analytically (rectification is a rotation about
  the camera centre): T_new = T_old @ rot(R1_old R1_new^T).
- One move tall -> look (0,-25,20,-30,0,90,0) on the merged executor: reached, no stop rule, all 8 torque on.
  Offline checks: lowest point >= 13.7 cm on straight and equal-speed paths; return planned in 6 steps (>= 13.8 cm).
- Board check (tools/motion/handeye_check.py, 10 frames, 38 corners): current file: board +13.4 mm above the
  table, spread 4.8 mm, tilt 4.9 deg; carried over: +11.8 mm, 2.8 mm, 3.7 deg -> better: written to
  calib/hand_eye.npz (old one in git). The remaining +12 mm matches the arm's sag (12-05 touch-off: real tool
  9-11 mm below FK); it is pose dependent.
- A hand was resting on the board under the arm during the check (arm holding still): no motion until hands clear.

### 04:36 physical (read-only) - observe from the look pose - data/observations/observe_20261206-043558.jpg
- Camera sees the table from x 6 to 49 cm. Found: "grey cup" (41.1, 18.6) cm, red strawberry "toy" (38.9, 10.7) cm,
  board ("cube", 24 x 12 cm, centre (31.0, -8.4)), two spurious "white cup" hits. Grounding DINO 5.7 s per pair.
- Every object is 41-45 cm from the base: outside the gripper-down reach (r 9-15.5 cm, config touch.reach_r_m),
  the workspace box (x <= 30 cm) and the 40 cm work area. The cup has to be placed within reach.

### 04:52 offline - reach analysis (tools/motion/reach_scan.py, merged IK, calibration of 02:51)
- Gripper down, tool z 5 cm: r 5.5-22.0 cm. Outer stop: J6 (wrist pitch) needs 97.4 deg, inside SafeArm's 5 deg
  margin below the URDF upper limit 101.1; at 23.0 cm J6 100.3 and the wrist links (Joint_05/Joint_06) collide.
  Inner stop: workspace box x >= 5 cm.
- Same at z 8 cm (view/travel height): r 8.0-17.0 cm, J6 margin at both ends: the origin of config
  touch.reach_r_m 9-15.5 cm (whole lift-over sequence at view height, Marc's 12-05 scan).
- Tilt outward at z 5 cm: 15 deg r 6.0-28.0 (J6 margin; 29 cm geometric limit); 30 deg r 8.5-30.0 (workspace box;
  without it 33.0, geometric); 45 deg r 10.0-30.0 (box; without it 37.5, geometric). Inner stops at 15-45 deg:
  gripper base vs shoulder bracket (Joint_02_1) self-collision.
- Calibrated arc vs URDF span (deg): J1 173.8/177.7, J2 186.5/184.7, J3 198.6/201.8, J4 199.5/200.9, J5 335.0/336.4,
  J6 177.7/180.0, J7 335.4/340.1, gripper 137.5/126.2. The mapper stretches each arc onto [lower, upper], so the
  URDF ends ARE the calibrated stops (no travel cut off); the differences are scale errors (J2 1.0 %, gripper 8.2 %).
