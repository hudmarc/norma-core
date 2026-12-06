# Gentle harvest: demo script (5 min + questions)

KA:IGNITE, Track 1 Robotics: "Define and solve your own delicate manipulation task using a robotic arm."
Slot: Sunday 13:30 per the event brief. `docs/motion/LOG.md` says 13:47 CET. Confirm which is right.

Roles: **S** = speaker, **O** = operator (at the laptop, hand near the stop).
Written against `claude-work-latest` at ccea0c6 (09:19). The code was still changing, so recheck any number marked
"since" against the final commit.
Sources: config `software/station/examples/robot-pick/config.yaml`, the git log of `claude-work-latest`,
`docs/motion/LOG.md`, and run output from today (`robot-pick/data/picks.csv`, terminal logs). The terminal logs
are not committed.

## Pre-flight (before the slot, not part of the 5 min)

- [ ] Station and arm API running, telemetry logger running with `--hold-on-stop`. Background agents paused
      (`tools/motion/agent_pause.py`). No other heavy jobs on the Mac: CPU load causes servo telemetry gaps.
- [ ] All 8 motors torque ON, arm at the look pose. The 12 V adapter (about 4 A, feeds all 8 servos) is within the
      operator's reach.
- [ ] Cup (paper, 9 cm high, 8 cm across) stands where releases have worked today. The rim-fit centres in the run
      output were (4.0-6.6, 10.0-17.4) cm from the base axis. Releases failed with the cup 29.9 cm out and with it
      11.8 cm from the base (no release posture found).
- [ ] Fruit about 10-25 cm from the base axis (where today's picks worked). Gripper-down picks reach 9-17 cm at
      travel height. Tilted picks (15 deg) reached strawberries about 22 and 25 cm out (09:07, 09:15).
- [ ] Rerun viewer on the big screen (map, depth, detector boxes, arm twin).
- [ ] Command ready, from `software/station/examples/robot-pick`:
      `uv run robot-pick task blueberry strawberry "red currant" --into cup --scan --real --rerun`.
      Every real move asks for `go` in the terminal, and `task` has no `--auto`. Today's runs fed the confirmations
      (the output shows no typed answers, and every "moving..." line offers Ctrl+C, not SPACE), but the exact
      launch line is not recorded. **The launch mode decides the stop keys** (see "If something goes wrong").
- [ ] **Demo buttons (alternative to the terminal):** from `software/station/examples/robot-pick` run
      `OMP_NUM_THREADS=2 python3 scripts/demo_ui.py` and open http://127.0.0.1:8090. "Demo: berries" runs the command
      above. "Demo: berries + tea" runs it, then `robot-pick teabag --into cup --real --rerun`, but only if the task
      exited 0. The page answers each `go` itself. Red **STOP** sends Ctrl+C to the run and then
      `POST /api/v1/arms/5B8E113005/hold`, and it holds even when idle. Ctrl+C in the UI's terminal does the same.
      Models load after the click.
- [ ] **Time the model load in rehearsal.** The run's own timer starts after the models load, so the 168 s below
      leaves the load out. With typed confirmations you can start the command before the slot: it loads the models
      and then waits at the first `go`.
- [ ] **Redcurrant go/no-go (open risk).** The jaws can't feel a redcurrant: every logged currant close ended at the
      8 mm floor gap ("reached", 8.4-8.5 mm), never stopped by contact. At 09:06 (76fd0ff) such a close counted as a
      miss, and at 09:14 a held currant was dropped later because of it. Since 9566e5a (09:17) it counts as
      "uncertain": the arm carries on and releases over the cup, and the end-of-round check retries the currant if it
      is still on the table. That check has to see a currant, often from the detector box alone with 0 depth points.
      The 09:18-09:19 runs did not find the currant at all. Rehearse this on the final code, or drop the currant from
      the command.
- [ ] Backup video: **to record.** None was found in the repo.

## Talk track

The 09:13 task run took 168 s for three items after the models had loaded. In it, consecutive grasps were 29-53 s
apart (`picks.csv`). Start it early and tie your lines to what the arm does, not to the clock. **Hard cut at 4:30 to the closing**, whatever the
arm is doing.

| Time | Audience sees | S says |
|---|---|---|
| 0:00-0:25 | Arm still at the look pose. Blueberries, a strawberry and a redcurrant on the table, and a paper cup. | "Robots grip by position: close to X millimetres. Soft fruit has no fixed X. A blueberry is 11 mm, a redcurrant 9, and they give way. Our task: pick each one and put it in a cup without bruising it. No teaching, no fixed positions." |
| 0:25-0:40 | **O** starts the command, or confirms the first `go` if it was started early. The models load (time this in rehearsal). | "Everything you'll see is live: cameras, detection, planning. What we configured: the cup's size, the fruit names, and a few size and colour rules for the detector." |
| sweep | The base turns -35 to +35 deg in about 3.5 s, then pauses while each kept frame is processed. The Rerun map fills in. | "Two webcams on the gripper act as a stereo pair. CREStereo turns them into depth. Grounding DINO finds 'blueberry' from plain text, with no training on our fruit. One sweep maps the whole field once." |
| before the 1st pick | Arm turns and opens its jaws on the way, then hovers. | "Before anything moves, it has already run the whole pick in a digital twin. More on that in a moment." |
| 1st close (blueberry) | Jaws creep shut and stop at about 10-12 mm. | "Watch the jaws: there's no target position. We cap the gripper motor's force. They stop when the fruit pushes back." |
| release | Arm rises through a folded posture, swings over the cup, opens slightly. The fruit drops in. | "The cup is taller than the gripper can reach down into, so it searches for the lowest upright posture over the rim and lets go there." |
| strawberry | Jaws stop at about 25 mm. | Tell the **before/after story** (below). |
| redcurrant (if kept) | Close stops at the 8 mm floor, terminal says "uncertain", the arm carries on to the cup. | "A redcurrant is about 9 mm and soft. We stop the jaws at 8 mm so it can't pop. At this size the gripper can't feel it, so the robot doesn't trust the grip: the check at the end of the round tells." |
| check | Arm back at the look pose, one more look. | "At the end of each round it looks again. Anything still outside the cup gets another try, up to 3 per fruit." |
| ~3:30-4:30 | Run finishing, or Rerun replay. | **Three technical highlights** (below). |
| 4:30-5:00 | Closing slide or the cup. | **Closing** (below). |

### Three technical highlights (about 20 s each)

1. **Grip by force, not distance.** Each gripper command carries its own servo torque limit (`max_load_pct`, new
   in our arm API). The jaw mechanism itself takes force to move: at 4 % they don't move, at 6 % they crawl, at 8 %
   they close (6.5 s). So the jaws close quickly to the fruit's width + 6 mm, then at 8 % down to a 25 mm gap, then
   at 6 %. The redcurrant uses the 10 % default above 25 mm, but it never touches the jaws that early. Small fruit
   also gets a floor: blueberry 9.5 mm, redcurrant 8 mm. In the logs, strawberries stop at 25-26 mm and blueberries
   at 10-12 mm.
2. **The whole pick is checked in the twin before anything moves.** From the arm's real joint angles it dry-runs
   above, hover, grasp, lift and back to look. Each move must pass IK, joint limits with a 5 deg margin, 1 cm table
   clearance, self-collision, and keep-out boxes around every other object (+8 mm) and the cup (+1.5 cm). It checks
   both the straight joint path and the equal-speed path the servos really follow. It searches three travel heights
   (7.5/6.5/5.5 cm) and jaw turns (+-180 deg, +90 deg for round fruit), then 15/25/35 deg tilted pick-ups for fruit
   out of gripper-down reach. Every rejected option is printed.
3. **Perception for small and awkward objects.**
   - Known heights for small fruit (blueberry 1.1 cm, redcurrant 0.9 cm): depth read a currant's top as 0.3-0.5 cm.
   - Berries too small for the depth map go where their camera ray meets the table, if depth doesn't disagree.
   - The cup's centre comes from a circle of its known 8 cm diameter fitted to its rim. That moved the centre 2.3-4.1
     cm in today's runs (mostly 3.7-3.9 cm), because the plain centroid leans toward the side the cameras see.
   - Label rules: aliases, size, colour and maximum height. The detector called a strawberry "currant", a redcurrant
     "strawberry", and the cup's red logo "strawberry".

### Before/after story (say it at the strawberry close)

> "At 06:05 this morning, our first real grasp closed the gripper fully at the motor's 50 % torque limit. It touched
> the strawberry at about 18 mm and squeezed it to 3 mm: crushed. By 06:36 we had a per-command force cap and the
> two-stage close. Since then the log shows 15 strawberry grasps, all stopping at 25-26 mm, and none crushed. Two
> more lessons came the hard way: a blueberry got marked at 8 %, so the last stage is 6 %; and a redcurrant popped at
> 07:19 as the jaws went on to 4 mm, so small fruit now has a minimum gap."

The "none crushed" claim is the team's visual check: nothing measures bruising. See `REAL_VS_SIMPLIFIED.md`.

### Closing (30 s)

> "Gentle harvest: grip by force and check every move in the twin first, with perception that copes with tiny
> fruit and with a cup the depth map can't see. Live today: perception, planning, the force cap, the twin check and the safety
> watchdog. Simplified: the cup's size is typed in, the fruit drops about 10 cm into it, and there's no force sensor.
> Our handout lists every model and library we reused, and what's real versus simplified. Thank you."

## If something goes wrong

1. **The arm does something unexpected:** **O** sends HOLD. Every servo's goal becomes its present position,
   torque stays on, and the arm does not drop. Say: "That's our stop: it freezes in place."
   - Confirmations typed (stdin is a terminal): **SPACE** during a move.
   - Confirmations fed or piped: only **Ctrl+C** works. SPACE is not read, and `t` is not offered. Ctrl+C outside
     a move ends the task, and the arm keeps its last goal with torque on.
   - From any shell: `POST /api/v1/arms/5B8E113005/hold` on the arm API (port 8020) is its emergency stop.
   - Run from the demo buttons page (:8090): the red **STOP**. It ends the run and sends that same HOLD.
2. **Off switch:** unplug the 12 V adapter. With typed confirmations you can also press `t` after a SPACE HOLD.
   **Both drop the arm**, so support it or keep it low over the table first. The team must confirm where the
   physical switch or plug is before the slot.
3. **Watchdog HOLD mid-run.** It trips on a gap of more than 100 ms in servo telemetry, a servo status bit, voltage
   under 10.2 V, temperature over 60 C, or lost torque. The arm freezes with torque on. Say: "The watchdog saw a gap
   in the motor telemetry and froze the arm. That's by design." **O:** check the logger line, then restart the task
   from the look pose.
4. **Missed or dropped fruit:** let the end-of-round check re-queue it (up to 3 tries). If the arm is stuck on one
   fruit, HOLD and move on to the highlights.
5. **"No safe way to pick it" or "no checked posture over the rim":** the twin refused it. That is the system
   working. Say so, then move the fruit or cup closer between rounds.
6. **Nothing works within 60 s of the start:** HOLD, switch to the recorded backup (**to record**), and narrate the
   same table over it.
