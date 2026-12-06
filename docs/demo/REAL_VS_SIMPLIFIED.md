# Gentle harvest: what is real, what is simplified

Honest list for judges ("say what is real and what is faked"). Written against `claude-work-latest` at ccea0c6
(09:19, 2026-12-06). Numbers come from `robot-pick/config.yaml`, the git log, `docs/motion/LOG.md`, and today's run
output (`robot-pick/data/picks.csv` and terminal logs, which are not committed).

## Real (live in the demo run)

- **Live perception.** Each run starts with a live sweep of the base (J1 -35 to +35 deg, about 3.5 s). Depth
  (CREStereo) and detection (Grounding DINO, text prompts) run on those frames. Object positions come from the arm's
  measured joints plus the hand-eye calibration. No fruit positions are hard-coded.
  - One exception: the cup's last found position (`data/last_<name>.json`) breaks ties between candidate cups.
- **Live planning.** IK, the approach search (travel height, jaw turn, tilt) and the release-posture search run
  during the run, from the arm's current joints.
- **Force-limited grip.** Every gripper close carries its own servo torque limit (`max_load_pct`): about 8 % (10 %
  default) down to a 25 mm jaw gap, then 6 %. The jaws stop where the fruit pushes back. Logged stops: strawberries
  25-26 mm (15 grasps since 06:24), blueberries 10-12 mm.
- **Twin check before every pick.** The whole pick (above, hover, grasp, lift, back to look) is dry-run in the twin:
  - IK and joint limits with a 5 deg margin;
  - at least 1 cm above the table, and no self-collision;
  - keep-out boxes around other objects and the cup;
  - both the straight and the equal-speed joint paths.

  Refused options are printed, and a refused pick does not move.
- **Safety layer.**
  - Telemetry watchdog with automatic HOLD. Stop rules: comm gap > 100 ms, servo status bit, voltage < 10.2 V,
    temperature > 60 C, lost torque.
  - Target := present before every torque-on, then torque read back on all 8 motors before any target is sent.
  - The stop-mirror race fixed (it had switched every motor's torque off at the start of moves).
  - Background agents paused during real moves.
  - Operator HOLD: SPACE when the confirmations are typed in a terminal, Ctrl+C when they are fed; also the arm
    API's `/hold` endpoint.
  - Every move checked against the workspace box, the 0.52 m work-area sphere, joint margin, table clearance, and a
    120 deg per-joint cap.
- **The fruit:** team to confirm on stage that it is real. The 06:05 strawberry was squeezed from about 18 mm
  contact to 3 mm and crushed (`picks.csv`, config comment). LOG 04:36 lists a `red strawberry "toy"`, which may be
  only the detector's label ("toy" is one of its prompts).

## Simplified, or limits

- **Cup size is configured, not measured:** 9 cm high, 8 cm across (`into.known_containers`). The cameras only
  locate it. Its centre comes from a circle of that fixed radius fitted to the rim, which moved the centre 2.3-4.1 cm
  from the plain centroid in today's runs (mostly 3.7-3.9 cm).
- **The fruit is dropped, not placed.** The arm can't reach down into a 9 cm cup. It releases over the rim with the
  jaw tips at 12.2-14.4 cm (model), tilted 19-45 deg in today's runs (the limit is 55), and the planner estimates a
  fall of about 10-11 cm. Only
  containers with a rim of 3.8 cm or less get the gentle lowered placement.
- **The rim release is checked after the pick, not before.** The twin check before a pick skips the tall-cup leg.
  The release posture is searched once the fruit is held (each of its moves is twin-checked before it runs). If none
  fits, the fruit is set back down. That happened with the cup 29.9 cm out and with it 11.8 cm from the base.
- **The detector needs help.** Grounding DINO swaps labels: a strawberry read as "currant", a redcurrant as
  "strawberry", the cup's red logo as "strawberry". We add aliases and per-fruit rules:
  - size: currant at most 2 cm, blueberry at most 2.2 cm, strawberry at least 2.5 cm;
  - colour: a small red thing is the currant, never the blueberry;
  - maximum height: fruit lies low.
- **Small fruit is half measured, half assumed.** Depth under-reads small dark fruit: a currant's top read 0.3-0.5
  cm. So known heights are used (blueberry 1.1 cm, redcurrant 0.9 cm), and berries too small for the depth map are
  placed along their camera ray onto the table.
- **No force sensor.** The grip uses the servo's torque limit, its load register and the jaw position.
  - "Intact" means the team looked at the fruit; nothing measures bruising.
  - All strawberry closes end at 25-26 mm, at the switch from 8 % to 6 %. How much the 8 % stage compresses a
    strawberry has not been measured.
  - Two failures shaped the caps. A blueberry was marked at 8 %, so the last stage is 6 %. A redcurrant popped at
    07:19 as the jaws went on to 4 mm, so small fruit has a floor (blueberry 9.5 mm, redcurrant 8 mm).
- **The redcurrant can't be felt.** Every logged currant close ended at the 8 mm floor, never stopped by contact.
  Since 09:17 that counts as "uncertain": the arm carries on and the end-of-round check decides. This depends on the
  check seeing a currant, which is often only a detector box with 0 depth points. It is not yet proven on the final
  code.
- **Comms gaps under CPU load.** The servo telemetry is clean when the Mac is idle (max gap 28 ms, p99 18 ms, LOG
  03:05). Under load, the watchdog's 100 ms comm rule trips: the training logger recorded stops at 100-104 ms, and the
  watchdog sent a HOLD for each (one HOLD request got HTTP 503).
  We pause background agents during real moves and keep other jobs off the Mac.
- **Sag.** The ST3215s run P-only (P/I/D 16/0/0), so the arm sags about 1 cm: tips 8.8-10.8 mm below the model in
  the 12-05 touch-off, +12 mm in the hand-eye check. Sag is not modelled; margins handle it:
  - jaw-tip floor 2.0 cm (1.6 cm for small fruit);
  - drop allowance 1.5 cm;
  - tilted picks keep the lowest jaw point 2.2 cm up;
  - 1.5 cm keep-out around the cup, because the lower jaw edge pushed it.
- **Sag-induced jaw tilt** is not measured or modelled. The only number is the hand-eye check's 3.7 deg residual
  board tilt at the look pose (LOG 04:33).
- **Joint 2 overload.** Servo protection drops output to 20 % after more than 25 % load for 2 s. Lifting the
  stretched-out arm straight into the drop posture tripped it. Now the arm rises through the folded look posture
  first, and transit runs at 35 % speed.
- **Equal-speed joint execution bends paths.** All joints move at the lead joint's speed (synchronized motion was
  wobbly and made J2 crawl), so the real path is not the straight joint line. In one checked move the equal-speed
  path dipped a jaw to 1.7 cm where the straight path stayed at least 6.6 cm up (LOG 03:29). The twin checks both
  paths.
- **Limited reach.** Gripper-down picks reach 9-17 cm from the base at travel height. Tilted picks (15/25/35 deg)
  reached strawberries about 22 and 25 cm out (09:07, 09:15). Fruit and cup are placed by hand inside that range.
- **Cameras.** Two separate webcams, not hardware-synced (about 15 ms apart). The sweep pairs each frame with
  interpolated joint readings and drops blurred or fast-moving frames. The camera latency (0.06 s) is an estimate,
  not calibrated.
- **Speed.** The 09:13 task run took 168 s for three items (one needed 3 attempts), not counting model loading.
  Consecutive grasps were 29-53 s apart. Grounding DINO runs on the CPU (the detector's default device;
  `compute.device` is not read) at about 3.5-4.0 s per image, both images per look.
- **Humans in the loop.** The operator places the fruit and cup, and starts the run. Each real move asks for `go`.
  Today's runs fed these confirmations rather than typing them, and the demo's launch mode is still to be decided:
  say which on stage.
- **Leader-arm rebuild.** No commit, config or code on this branch refers to a second arm, and robot-pick drives
  only the follower. The rebuild's status is **unknown**. It is **not used by the demo code**.
- **Fin Ray TPU fingers** (in `hardware/pgripper/finray`): **unknown** whether they are mounted.
- **Recorded backup:** **to record.** None is in the repo.
