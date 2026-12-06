"""Station side of the second-arm emotes (app/emotes.py): small RELATIVE moves in raw servo steps.

Runs in the elrobot-ik API's environment (it has the station client and the protobufs; robot-pick's has neither):

    <elrobot-ik-api>/.venv/bin/python -I robot_pick/app/emote_runner.py --spec '<json>' [--dry-run]

stdlib only at module level and no robot_pick imports, so robot-pick's tests import it with a fake bus.

Every check fails closed and writes NOTHING (exit 2) when:
  - the emote bus is the main arm (spec main_bus) or reads >= 10 V (a 12 V follower), or is missing / incomplete;
  - the station's mirroring state names either bus (source or target), or cannot be read (an empty or missing
    queue = mirroring never ran = ok);
  - the motor frame is stale, a motor reports an error or a protection flag, the supply is outside 6.0-9.0 V;
  - a torque-on motor is far from its own goal (blocked or moving), or a target would leave 64..4031 steps;
  - an offset is above 170 steps (15 deg) or the speed above 300 steps/s (hard caps, whatever the spec says).

Write order (the operator's rule: target := present before any torque-on; a goal write energizes the servo):
  1. goal := present for every motor on the second arm whose torque is off (spec hold_all, default: they energize
     in place and the arm holds its posture; after a power cycle every goal register reads 0);
  2. torque on for the emote motors, then the torque readback;
  3. per keyframe: speed + accel (own pack; this arm's registers read 1-8 steps/s), then the goals;
     mirroring and the frame are checked again before every goal pack.
The start is each motor's goal register when torque is on (the present position sags under load: returning to it
would creep the arm down with every emote), the present position when it was off. The last keyframe is the start.
On a stall (in time, a motor still further from its target than half its own move, at least 2 x tol, at most
stall_tol), a fault, mirroring appearing or a lost station mid-
emote: goal := present on the emote motors (hold where they are), exit 3, and a latch file stops later emotes until
someone has looked at the arm and deleted it. Torque is never switched off (the arm would fall).

Only the second arm's bus is written (hold writes for its limp motors, goals for the emote motors); the main arm's
bus is never written.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from dataclasses import dataclass

STEPS_PER_REV = 4096
MAX_OFFSET_STEPS = 170       # 15 deg
MAX_SPEED = 300              # steps/s
MAX_ACCEL = 50               # x100 steps/s^2
MIN_STEP, MAX_STEP = 64, 4031  # targets never near the 0/4095 wrap (a goal across it turns the long way round)
FOLLOWER_MIN_V = 10.0        # a 12 V bus is a follower: never the emote arm
VOLT_BAND = (6.0, 9.0)       # the 7.4 V servos on a ~7.5 V supply
MAX_FRAME_AGE_MS = 500
GOAL_NEAR_STEPS = 40         # torque on and further than this from its goal: blocked or moving, refuse
MIRRORING_QUEUE = "inference/mirroring"

OK, REFUSED, ABORTED, BUSY, LATCHED = 0, 2, 3, 4, 5


class Refused(Exception):
    """A pre-check failed: nothing was written."""


class Abort(Exception):
    """Something went wrong mid-emote: the motors are held where they are."""


@dataclass(frozen=True)
class Motor:
    pos: int
    goal: int
    torque: bool
    volt: float
    fault: str  # "" when healthy


# -- the plan --------------------------------------------------------------------------------------------------

MODES = ("emote", "relax", "read", "home")
HOME_MAX_STEPS = 683  # 60 deg: `home` refuses a motor further than this from its recorded step


def validate(spec: dict) -> None:
    """Hard caps, whatever the spec says (app/emotes.py applies the same ones when it builds the spec)."""
    mode = spec.get("mode", "emote")
    if mode not in MODES:
        raise Refused(f"unknown mode {mode!r}")
    for k in ("bus", "main_bus", "motors", "speed", "accel") + (("keyframes",) if mode == "emote" else ()):
        if k not in spec:
            raise Refused(f"spec has no {k!r}")
    if not spec["bus"] or spec["bus"] == spec["main_bus"]:
        raise Refused(f"the emote bus {spec['bus']!r} is the main arm ({spec['main_bus']}): never")
    for v in [spec["speed"]] + list(spec.get("frame_speeds") or []):
        if not 1 <= int(v) <= MAX_SPEED:
            raise Refused(f"speed {v} outside 1..{MAX_SPEED} steps/s")
    if not 1 <= int(spec["accel"]) <= MAX_ACCEL:
        raise Refused(f"accel {spec['accel']} outside 1..{MAX_ACCEL}")
    motors = [int(m) for m in spec["motors"]]
    if not motors or any(not 1 <= m <= 8 for m in motors):
        raise Refused(f"motor ids {motors} not within 1..8")
    if mode == "home":
        home = spec.get("home") or {}
        if sorted(int(m) for m in home) != sorted(motors):
            raise Refused(f"the recorded home has motors {sorted(home)}, expected {sorted(motors)}")
    if mode != "emote":
        return
    if not spec["keyframes"]:
        raise Refused("no keyframes")
    for k, frame in enumerate(spec["keyframes"]):
        for m, d in frame.items():
            if int(m) not in motors:
                raise Refused(f"keyframe {k}: motor {m} is not an emote motor")
            if abs(int(d)) > MAX_OFFSET_STEPS:
                raise Refused(f"keyframe {k}: motor {m} offset {d} steps > {MAX_OFFSET_STEPS} (15 deg)")


def plan_targets(spec: dict, start: dict[int, int]) -> list[dict[int, int]]:
    """Absolute goals per keyframe (only the emote motors), then the start again."""
    motors = [int(m) for m in spec["motors"]]
    out = []
    for frame in spec["keyframes"]:
        off = {int(m): int(d) for m, d in frame.items()}
        out.append({m: start[m] + off.get(m, 0) for m in motors})
    out.append({m: start[m] for m in motors})
    for k, goals in enumerate(out):
        for m, g in goals.items():
            if not MIN_STEP <= g <= MAX_STEP:
                raise Refused(f"motor {m}: target {g} outside {MIN_STEP}..{MAX_STEP} (start {start[m]}): no wrap")
    return out


def check_bus(spec: dict, motors: dict[int, Motor] | None, age_ms: float | None) -> None:
    if motors is None:
        raise Refused(f"bus {spec['bus']} not on the station")
    if age_ms is None or age_ms > MAX_FRAME_AGE_MS:
        raise Refused(f"motor state is stale ({age_ms} ms)")
    for m in (int(x) for x in spec["motors"]):
        if m not in motors:
            raise Refused(f"motor {m} missing on bus {spec['bus']}")
    for i, s in motors.items():
        if s.volt >= FOLLOWER_MIN_V:
            raise Refused(f"bus {spec['bus']} reads {s.volt:.1f} V on motor {i}: a 12 V (follower) arm, never")
    for m in (int(x) for x in spec["motors"]):
        s = motors[m]
        if s.fault:
            raise Refused(f"motor {m}: {s.fault}")
        if not VOLT_BAND[0] <= s.volt <= VOLT_BAND[1]:
            raise Refused(f"motor {m}: supply {s.volt:.1f} V outside {VOLT_BAND[0]}-{VOLT_BAND[1]} V")


def check_mirroring(spec: dict, mirrorings: list[tuple[str, list[str]]]) -> None:
    buses = {spec["bus"], spec["main_bus"]}
    for src, targets in mirrorings:
        if src in buses or buses & set(targets):
            raise Refused(f"station mirroring is active ({src} -> {', '.join(targets)}): moving the second arm "
                          "could move the main arm. Stop the mirroring first")


def start_positions(spec: dict, motors: dict[int, Motor]) -> tuple[dict[int, int], dict[int, int]]:
    """(start per emote motor, goal := present writes for the torque-off ones). With hold_all (default) every
    limp, healthy motor on the bus is energized in place, like the arm API does before a move: a nod must not swing
    a limp shoulder. After a power cycle every goal register reads 0, so this write must come before any torque-on."""
    start, hold = {}, {}
    for m in (int(x) for x in spec["motors"]):
        s = motors[m]
        if s.torque:
            if abs(s.goal - s.pos) > GOAL_NEAR_STEPS:
                raise Refused(f"motor {m} is {abs(s.goal - s.pos)} steps off its goal (blocked or still moving)")
            start[m] = s.goal
        else:
            start[m] = hold[m] = s.pos
    if spec.get("hold_all", True):
        hold.update({i: s.pos for i, s in motors.items() if not s.torque and not s.fault and 1 <= i <= 8})
    return start, hold


def plan_home(spec: dict, motors: dict[int, Motor]) -> list[dict[int, int]]:
    """One keyframe: every motor to its recorded home step; refused when one is > 60 deg away or near the wrap."""
    home = {int(m): int(v) for m, v in spec["home"].items()}
    for m, g in home.items():
        if not MIN_STEP <= g <= MAX_STEP:
            raise Refused(f"motor {m}: home {g} outside {MIN_STEP}..{MAX_STEP}")
        d = abs(g - motors[m].pos)
        if d > HOME_MAX_STEPS:
            raise Refused(f"motor {m} is {d} steps ({d * 360 / STEPS_PER_REV:.0f} deg) from home, more than 60 deg: "
                          "pose it closer by hand (relax) first")
    return [home]


def frame_speed(spec: dict, k: int) -> int:
    """Speed of keyframe k (frame_speeds per keyframe; the return to the start uses the last one)."""
    fs = list(spec.get("frame_speeds") or [])
    return int(fs[min(k, len(fs) - 1)]) if fs else int(spec["speed"])


# -- execution -------------------------------------------------------------------------------------------------

async def _relax(bus, spec: dict, motors: dict[int, Motor], log) -> int:
    """goal := present, then torque OFF on every motor of the second arm: it goes limp (the operator holds it)."""
    ids = sorted(motors)
    try:
        await bus.send([("goal", {m: motors[m].pos for m in ids if not motors[m].fault})])
        await bus.send([("torque", ids, False)])
        await bus.sleep(0.2)
        now, _ = await bus.snapshot()
        on = [m for m in ids if now and m in now and now[m].torque]
        if on:
            log(f"relax: motors {on} still read torque ON")
            return ABORTED
        log(f"relaxed: motors {ids} limp; pose the arm by hand, then `robot-pick emote record-home`")
        return OK
    except Exception as e:  # noqa: BLE001
        log(f"relax failed ({type(e).__name__}): {e}")
        return ABORTED


def _record(spec: dict, motors: dict[int, Motor], log) -> int:
    """Read-only: the present step of every motor -> spec home_path (JSON)."""
    steps = {str(m): motors[m].pos for m in sorted(motors)}
    rec = {"bus": spec["bus"], "time": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": steps,
           "torque": {str(m): motors[m].torque for m in sorted(motors)}}
    path = spec.get("home_path")
    if not path:
        log("record-home: no home_path in the spec")
        return REFUSED
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    log(f"home recorded to {path}: {steps}")
    return OK


async def run(bus, spec: dict, log=print) -> int:
    """bus: async snapshot() -> ({id: Motor} | None, frame age ms); async mirrorings() -> [(source, [targets])]
    (raises when unreadable); async send(ops) with ops [("goal", {id: steps}) | ("torque", [ids], bool) |
    ("speed", {id: v}) | ("accel", {id: a})] as one pack.
    spec mode: emote (default) | relax (goal := present, torque off, all 8) | read (record the home pose, no write) |
    home (every motor to its recorded step, slowly, ends holding)."""
    mode = spec.get("mode", "emote")
    try:
        validate(spec)
        motors, age = await bus.snapshot()
        check_bus(spec, motors, age)
        if mode == "read":
            return _record(spec, motors, log)
        try:
            mir = await bus.mirrorings()
        except Exception as e:  # noqa: BLE001 - unreadable mirroring state: refuse, do not guess
            raise Refused(f"cannot read the station's mirroring state ({e}): not moving") from e
        check_mirroring(spec, mir)
        if mode == "relax":
            return await _relax(bus, spec, motors, log)
        start, hold = start_positions(spec, motors)
        if mode == "home":  # goal := present on all 8 first (lead 11:20), whether they hold or not
            hold = {m: motors[m].pos for m in (int(x) for x in spec["motors"])}
        targets = plan_home(spec, motors) if mode == "home" else plan_targets(spec, start)
    except Refused as e:
        log(f"{mode} refused, nothing written: {e}")
        return REFUSED

    ids = [int(m) for m in spec["motors"]]
    accel = int(spec["accel"])
    tol, stall_tol = int(spec.get("tol_steps", 15)), int(spec.get("stall_tol_steps", 60))
    label = mode if spec.get("name") == mode else f"{mode} {spec.get('name', '?')}"
    log(f"{label} on bus {spec['bus']}: motors {ids}, start {start}, "
        f"{len(targets)} goals at {[frame_speed(spec, k) for k in range(len(targets))]} steps/s")
    written = True  # from here on a write may have landed: any failure ends with goal := present
    try:
        if hold:
            await bus.send([("goal", dict(hold))])  # target := present before any torque-on
        await bus.send([("torque", ids, True)])
        await bus.sleep(0.15)
        motors, age = await bus.snapshot()
        held = sorted(set(ids) | set(hold))
        if motors is None or any(not motors[m].torque for m in held if m in motors):
            raise Abort(f"torque readback: {[m for m in held if motors and not motors[m].torque]} still off")
        cur = dict(start)
        for k, goals in enumerate(targets):
            motors, age = await bus.snapshot()
            try:
                check_bus(spec, motors, age)
                check_mirroring(spec, await bus.mirrorings())
            except Exception as e:  # noqa: BLE001
                raise Abort(str(e)) from e
            speed = frame_speed(spec, k)
            await bus.send([("speed", {m: speed for m in ids}), ("accel", {m: accel for m in ids})])
            await bus.send([("goal", dict(goals))])
            dist = max(abs(goals[m] - cur[m]) for m in ids)
            # stalled = further off than half its own move (a 57-step move that did not start at all is a stall,
            # not sag), at least 2 x tol (a still motor holding under load), at most stall_tol
            # (a motor not asked to move in this keyframe keeps its earlier sag: only stall_tol applies to it)
            limit = {m: stall_tol if goals[m] == cur[m] else min(stall_tol, max(2 * tol, abs(goals[m] - cur[m]) // 2))
                     for m in ids}
            t_max = 0.6 + 2.0 * dist / speed + speed / (accel * 100.0)
            t_end = bus.clock() + t_max
            while True:
                await bus.sleep(0.03)
                motors, age = await bus.snapshot()
                if motors is None or age is None or age > MAX_FRAME_AGE_MS:
                    raise Abort("lost the motor state mid-emote")
                bad = [m for m in ids if motors[m].fault]
                if bad:
                    raise Abort(f"motors {bad}: {[motors[m].fault for m in bad]}")
                err = {m: abs(motors[m].pos - goals[m]) for m in ids}
                if max(err.values()) <= tol:
                    break
                if bus.clock() > t_end:
                    far = {m: e for m, e in err.items() if e > limit[m]}
                    if far:
                        raise Abort(f"stalled at keyframe {k}: motors {far} steps short after {t_max:.1f} s")
                    break  # sag under load, within stall_tol: carry on
            cur = goals
        log(f"{label} done: " +("at home, holding" if mode == "home" else "back at the start"))
        return OK
    except Abort as e:
        log(f"{mode} ABORTED: {e}")
    except Exception as e:  # noqa: BLE001 - the station connection or anything else
        log(f"{mode} ABORTED ({type(e).__name__}): {e}")
    if written:  # hold where they are
        with contextlib.suppress(Exception):
            motors, _ = await bus.snapshot()
            if motors:
                await bus.send([("goal", {m: motors[m].pos for m in ids if m in motors})])
                log(f"held motors {ids} where they are")
    return ABORTED


# -- the real station (elrobot-ik's client) --------------------------------------------------------------------

class StationBus:
    def __init__(self, url: str, serial: str, dry_run: bool):
        self.url, self.serial, self.dry_run = url, serial, dry_run
        self.client = None
        self.sent: list = []

    async def open(self) -> None:
        from elrobot_ik.station.client import StationClient

        self.client = StationClient(self.url, reconnect_delay_s=0.5, write_timeout_s=2.0)
        await self.client.start()
        if not await self.client.wait_connected(5.0) or not await self.client.wait_frame(5.0):
            raise Refused(f"station {self.url} not reachable or no motor state")

    async def close(self) -> None:
        if self.client is not None:
            await self.client.stop()

    async def snapshot(self):
        from elrobot_ik.station import registers as R
        from elrobot_ik.station.proto import st3215_pb2

        frame = self.client.latest_frame
        if frame is None:
            return None, None
        state = st3215_pb2.InferenceState.FromString(frame)
        for b in state.buses:
            if b.bus.serial_number != self.serial:
                continue
            out = {}
            for m in b.motors:
                d = bytes(m.state)
                fault = ""
                if m.HasField("error") and (m.error.description or m.error.kind):
                    fault = f"station error {m.error.description or m.error.kind}"
                elif R.has_error(d):
                    fault = "status " + (", ".join(R.status_flags(d)) or "truncated snapshot")
                out[m.id] = Motor(R.present_position(d), R.goal_position(d), R.torque_enabled(d), R.voltage_v(d), fault)
            return out, self.client.frame_age_ms()
        return None, self.client.frame_age_ms()

    async def mirrorings(self) -> list[tuple[str, list[str]]]:
        from elrobot_ik.station.client import StationError
        from elrobot_ik.station.proto import mirroring_pb2

        try:
            entries = await self.client.read_tail(MIRRORING_QUEUE, 1, timeout_s=2.0)
        except StationError as e:
            if e.code == "not_found":  # the queue never existed: mirroring never ran
                return []
            raise
        if not entries:
            return []
        state = mirroring_pb2.RxEnvelope.FromString(entries[-1][1]).state
        return [(m.source.id.unique_id, [t.id.unique_id for t in m.targets]) for m in state.mirroring]

    async def send(self, ops) -> None:
        from elrobot_ik.station import commands as C

        cmds = []
        for op in ops:
            if op[0] == "goal":
                cmds.append(C.goal_command(self.serial, op[1]))
            elif op[0] == "torque":
                cmds.append(C.torque_command(self.serial, op[1], op[2]))
            elif op[0] == "speed":
                cmds.append(C.speeds_command(self.serial, op[1]))
            elif op[0] == "accel":
                cmds.append(C.accels_command(self.serial, op[1]))
            else:
                raise ValueError(f"unknown op {op[0]}")
        self.sent.append(ops)
        if self.dry_run:
            print(f"  [dry run, not sent] {ops}")
            return
        await self.client.send_commands(cmds)

    async def sleep(self, s: float) -> None:
        await asyncio.sleep(s)

    @staticmethod
    def clock() -> float:
        return time.monotonic()


class DryRunBus(StationBus):
    """Reads the real station; every write is printed, not sent; the motors 'arrive' at once."""

    def __init__(self, url: str, serial: str):
        super().__init__(url, serial, dry_run=True)
        self.virtual: dict[int, int] = {}
        self.torque: dict[int, bool] = {}

    async def snapshot(self):
        motors, age = await super().snapshot()
        if motors is None:
            return motors, age
        return {i: Motor(self.virtual.get(i, s.pos), self.virtual.get(i, s.goal), self.torque.get(i, s.torque),
                         s.volt, s.fault) for i, s in motors.items()}, age

    async def send(self, ops) -> None:
        await super().send(ops)
        for op in ops:
            if op[0] == "goal":  # a goal write energizes the servo
                self.virtual.update(op[1])
                self.torque.update({i: True for i in op[1]})
            elif op[0] == "torque":
                motors, _ = await StationBus.snapshot(self)
                for i in op[1]:
                    if op[2]:
                        self.virtual.setdefault(i, motors[i].goal if motors[i].torque else motors[i].pos)
                    self.torque[i] = op[2]


# -- one emote at a time, latch after a stall -----------------------------------------------------------------

@contextlib.contextmanager
def exclusive(lock_path: str):
    import fcntl

    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    f = open(lock_path, "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        f.close()


async def amain(spec: dict, dry_run: bool) -> int:
    latch = spec.get("latch_path")
    moves = spec.get("mode", "emote") in ("emote", "home")  # relax and record-home work while latched (recovery)
    if moves and latch and os.path.exists(latch) and not dry_run:
        with open(latch) as f:
            print(f"emotes latched off after an earlier abort: {f.read().strip()}\n"
                  f"look at the second arm, then delete {latch}")
        return LATCHED
    with exclusive(spec.get("lock_path") or "/tmp/robot_pick_emote.lock") as got:
        if not got:
            print("another emote is running: skipped")
            return BUSY
        bus = DryRunBus(spec["station_url"], spec["bus"]) if dry_run else \
            StationBus(spec["station_url"], spec["bus"], dry_run=False)
        try:
            try:
                await bus.open()
            except Refused as e:
                print(f"{spec.get('mode', 'emote')} refused, nothing written: {e}")
                return REFUSED
            rc = await run(bus, spec)
        finally:
            await bus.close()
        if rc == ABORTED and moves and latch and not dry_run:
            with open(latch, "w") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {spec.get('mode', 'emote')} {spec.get('name')} aborted "
                        "(see the emote log)\n")
        return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True, help="JSON from app/emotes.py build_spec")
    ap.add_argument("--dry-run", action="store_true", help="read the real station, print the writes, send nothing")
    a = ap.parse_args(argv)
    try:
        spec = json.loads(a.spec)
        spec["keyframes"] = [{int(k): int(v) for k, v in f.items()} for f in spec.get("keyframes") or []]
        if spec.get("home"):
            spec["home"] = {int(k): int(v) for k, v in spec["home"].items()}
        return asyncio.run(amain(spec, a.dry_run))
    except Exception as e:  # noqa: BLE001
        print(f"emote runner failed ({type(e).__name__}): {e}")
        return REFUSED


if __name__ == "__main__":
    sys.exit(main())
