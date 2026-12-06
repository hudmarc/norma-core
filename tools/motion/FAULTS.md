# Fault-injection scenarios for the motion executor (offline)

Every recovery or stop path the executor must handle. For each one:
- **Inject**: what to inject.
- **Executor must**: what the executor must do.
- **Check offline**: how to verify it offline. That means a telemetry log, written by the synthetic generator
  (`tools/motion/synth.py`) or by the executor running against a simulated station, plus `stopcheck.py` and
  `bench.py` over that log.

Stop rules and thresholds are the lead's safety protocol (`stopcheck.py --help`; same defaults as the live
`telemetry_logger.py` watchdog).

**HOLD** means: every servo's goal is set to its present position and torque stays on (arm API `POST /arms/{id}/hold`).
After any stop the executor reports the move as `fault` (or `held`). It must not start another move or switch torque
back on by itself; the operator clears the stop.

## Wiring to a simulated station (for subagent B)

The simulated station should expose these injection hooks, each taking a start time and a duration:

| hook | effect on what the station publishes |
|---|---|
| `volt(motors, v)` | present voltage (0x3E) |
| `status(motor, bits)` | status register 0x41 |
| `torque_drop(motor)` | torque enable (0x28) reads 0, motion stops, gravity sag |
| `sag(motor, steps_per_s)` | position drifts with torque on (overload protection: output down to 20 %) |
| `load(motor, permille)` | present load (0x3C) |
| `temp(motor, c)` | present temperature (0x3F) |
| `freeze(ms)` | no frames published |
| `fail_reads(motor, n)` | station error on the motor entry for n frames |
| `drop_motor(motor, n)` | motor missing from the frame for n frames |
| `ignore_writes(motor, address)` | a write is acknowledged but the register keeps its old value |
| `stale_goal(motor, steps)` | goal register set away from present while torque is off |
| `block(motor, at_steps)` | the joint cannot pass this position: pos stops, load rises |

Run the executor against it with `telemetry_logger.py --out <file>`. Then assert on
`stopcheck.evaluate(read_session(file))` (first stop rule, motor, time) and on the executor's final status in the
`move_end` event. `synth.py` scenarios already produce the expected logs for the detector side. They are covered in
`tools/motion/tests/test_motion_*.py`, so detector and executor can be tested separately.

## Scenarios

**1. Supply sag / brownout mid-move**
- **Inject**: all servos at 9.4 V for 300 ms with status bit 0. J2 and J3 drop torque, with no command, and sag.
  `synth.voltage_collapse`.
- **Executor must**: stop at the first frame pair below 10.2 V, or at the first status bit, whichever comes first.
  Send HOLD, end the move as `fault`, and send no further waypoints. Do not re-enable torque on J2/J3.
- **Check offline**: `voltage` stop on all 8 motors, `status` (voltage) on all 8, and `torque_off` on 2 and 3
  (collapse, with sag) are all at the dip time. bench reports volt_min 9.4 and collapse candidates 2 and 3.

**2. Single-sample voltage glitch**
- **Inject**: one frame at 9.9 V on one motor.
- **Executor must**: not stop (the 2-frame rule) and continue.
- **Check offline**: stopcheck lists it as `info`, not `stop`. Covered by
  `test_single_frame_voltage_dip_is_info_not_stop`.

**3. Overload protection trip**
- **Inject**: J3 load at 32 % for more than 2 s, then status bit 5 (overload). J3 sags with torque on, then torque
  reads off. `synth.overload`.
- **Executor must**: stop at the status bit, before the sag becomes a collapse. Send HOLD and do not push the
  blocked joint further (its goal is set to where it stopped, as `_relieve` does). End the move as `fault`.
- **Check offline**: stops in this order: `status` m3 (overload), then `tracking` m3 (hold: > 5° short of goal for
  ≥ 200 ms), then `torque_off` m3.

**4. Collapse: torque off with no command**
- **Inject**: any holding joint reads torque 0 and no 0x28=0 write was logged within -0.5..+0.25 s.
- **Executor must**: stop, HOLD the rest, `fault`. Never re-enable automatically: support the arm first.
- **Check offline**: `torque_off` stop with sag over the next 1 s. bench lists it as a collapse candidate. Without
  cmd records in the log it is flagged "cannot rule out a command".

**5. Operator torque release (negative control)**
- **Inject**: a 0x28=0 write to all motors. The cmd record lands after the torque-off frames (poll lag).
  `synth.commanded_release`.
- **Executor must**: treat this as not a fault. The move ends `held` or `torque_released` and SafeArm.driven
  becomes False.
- **Check offline**: no stops; 8 `info` torque_off entries marked "commanded".

**6. Overheat**
- **Inject**: one motor temperature above 60 °C, or status bit 2.
- **Executor must**: stop, HOLD, `fault`. Do not move again until the motor is below the limit.
- **Check offline**: `temperature` stop (`test_temperature`) and/or `status` (overheat).

**7. Overcurrent / angle-sensor bit**
- **Inject**: status bit 3 or bit 1 on one motor.
- **Executor must**: stop, HOLD, `fault`. An angle-sensor bit also means the joint angle cannot be trusted: no
  further motion.
- **Check offline**: `status` stop naming the bit.

**8. Blocked joint (obstacle, jaws on the table)**
- **Inject**: `block(J2)` partway to the goal: pos stops more than 60 steps short and load rises.
- **Executor must**: report `stalled`. Do not nudge (residual > max_nudge_steps). Set the goal to where the joint
  stopped (`_relieve`) and end the sequence.
- **Check offline**: `tracking` (hold) stop if the joint stays > 5° short for ≥ 200 ms with torque on. bench
  shows `goal_reg_err_max_steps` > 60 and a large joint error.

**9. Load sag within tolerance (P-only servos)**
- **Inject**: the joint ends 25-29 steps short under load.
- **Executor must**: nudge up to max_nudges and report `reached`. This is not a stop: 29 steps is 2.5°, under 5°.
- **Check offline**: no `tracking` stop. bench joint error under 3°.

**10. Joints off the straight path (bug 2 signature)**
- **Inject**: one speed and accel for all joints (the current `_execute`). `synth.unsync`.
- **Executor must** (after the fix): synchronize the joints, so this scenario must not occur. Until then, if path
  tracking trips, HOLD.
- **Check offline**: stopcheck `tracking` (path) stop on the longest-travel joint. bench shows arrival spread above
  300 ms and progress spread above 0.4. The xfail `test_joints_arrive_together_on_the_straight_joint_path` will flip.

**11. Stale goal register at torque enable (bug 3)**
- **Inject**: `stale_goal(J4, +300)` while torque is off, then a move.
- **Executor must** (after the fix): write goal = present, or the new goal, before torque on, so there is no jump.
- **Check offline**: within the first 100 ms after torque-on, no joint moves towards the stale goal; a jump shows as a
  `tracking` (path) deviation at the start of the move. The xfail `test_goal_is_written_before_torque_comes_on`
  will flip.

**12. Station frame gap / comms lost**
- **Inject**: `freeze(250 ms)`. `synth.frame_gap`.
- **Executor must**: stop sending waypoints. When frames resume, re-read the state before deciding anything. A gap
  over 100 ms during a move means HOLD and `unknown`/`fault`.
- **Check offline**: `comm` stop starting at the last frame before the gap, duration 270 ms. bench reports frame
  gaps max 270 and over_100ms 1.

**13. Failed reads on one motor**
- **Inject**: `fail_reads(J5, 3)` and `drop_motor(J6, 2)`.
- **Executor must**: stop after 2 consecutive failed reads; HOLD if the bus still answers; `fault`.
- **Check offline**: `comm` stops for m5 (3 frames) and m6 (2 frames). A single failed read is not a stop
  (`test_one_failed_read_is_not_a_stop`).

**14. Station error / reconnect**
- **Inject**: a `station_error` or `reconnect` comm record, or the station websocket closes.
- **Executor must**: report the move as `unknown` (the arm API already does when frames go stale). Do not continue
  the sequence; re-check state after reconnect.
- **Check offline**: `comm` stop on the record (`test_station_error_record_is_a_comm_stop`).

**15. Goal write not taken**
- **Inject**: `ignore_writes(J4, 0x2A)`. `synth.readback`.
- **Executor must**: re-send once. If the readback still disagrees, stop, HOLD, `fault`.
- **Check offline**: `readback` stop on m4 with the commanded and the read value.

**16. Torque-on not taken**
- **Inject**: `ignore_writes(J3, 0x28)` on enable.
- **Executor must**: refuse to send the goal (a limp joint would not follow) and `fault`.
- **Check offline**: `readback` stop "torque commanded on, never reads on".

**17. IK branch flip between waypoints**
- **Inject**: two consecutive goals a few mm apart at the tool with J7 differing by 170°. `synth.ik_flip`.
- **Executor must**: refuse the second plan, or re-seed IK with the previous goal (nearest solution), before
  moving. A large wrist swing near the table is a collision risk the path check may not see.
- **Check offline**: bench `ik_flips_between_moves` (target_xyz or FK) and `ik.flip` within the move.

**18. Path clips the table with a body that is not checked (bugs 4, 5)**
- **Inject**: a goal whose gripper housing is about 17 mm in the table while link origins and the tcp stay above
  1 cm. Separately, a pose with only jaw 01 in the table.
- **Executor must**: refuse before moving (SafeArm mesh clearance; arm API collision pairs restored).
- **Check offline**: bench `clearance.body_z_min_m` < 0 while `tool_z_min_m` > 0. The xfails in
  `test_regression_clearance.py` and `test_regression_motion_safety.py` (bug 5) will flip.

**19. Newer command supersedes a running move**
- **Inject**: a second move request while the first is moving.
- **Executor must**: the old move reports `unknown` and only the newest goals are written (the ticket logic). The
  executor must not resume the old plan's waypoints.
- **Check offline**: in the log, after the second `move_start` no goal write carries the first move's goals.
  `stopcheck` readback stays clean.

**20. Gripper closes on an object**
- **Inject**: `block(gripper)` mid-close.
- **Executor must**: report `stalled` with a bounded squeeze (goal = stop point ± gripper_squeeze_steps). This is
  not a fault.
- **Check offline**: no `tracking` stop on m8. The squeeze residual of 60 steps is about 5.3°, so stopcheck
  leaves the gripper out of tracking by default (`--track-gripper 1` includes it). bench m8 goal error ≤ 60 steps
  (`test_gripper_squeeze_is_not_a_tracking_stop`).

## Offline-check notes and limits

- The v1 log has no time-parametrised reference trajectory, so stopcheck's tracking rule uses two references:
  - the goal register while a servo reports `moving = 0`;
  - the straight joint path, at the move's median progress, inside move windows.

  The executor's own reference-based tracking check has to be tested inside the executor.
- cmd records carry the logger's poll time, up to about 100 ms after the send. Rules that pair commands with
  frames use two-sided windows: torque-off -0.5/+0.25 s; readback from 0.3 s after the write until 0.25 s before
  the next one.
- Leader-to-follower mirroring writes goals outside the station command queue, so expect `readback` hits while
  mirroring is on.
- The wrist camera and its cable are not in the URDF, so no clearance check covers them.
- Frame rate. The lead's 60 s limp baseline (`logs/motion/20261206-030531.jsonl`) averages ~114 Hz, delivered in
  bursts: median host gap 4.7 ms, p99 18 ms. The frame-count persistence rules (voltage 2 frames, failed reads 2
  frames) therefore cover only ~10-20 ms instead of the 40 ms intended at 50 Hz.
- Read glitches. The same log has isolated readings on m6-m8: m8 at 10.4 V for 3 consecutive frames, and 37-46 °C
  spikes that last 1-3 frames on a 31 °C motor. They never hit two motors at once and never coincide with a
  position change, which fits per-register read glitches (a hypothesis). Consider time-based persistence (ms) for
  the voltage rule.
