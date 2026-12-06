"""Station-side helper for setup-robot.sh: read-only checks, the hand-calibration sweep and Freeze.

Runs in the arm API's environment (it has the station client and the protobufs):

    uv run --project software/station/examples/elrobot-ik-api python scripts/robot_setup_helper.py <command>

Commands:
  wait-bus [--timeout S]        wait until the station reports the follower bus with motors 1-8
  status                        per-motor table and a health verdict (exit 1 unhealthy, 2 no station/bus)
  calibrated                    exit 0 if every motor has a frozen calibration, 1 if none, 3 if partial
  torqued                       print the motors with torque on, comma-separated
  torque-off --motors 1,2,...   torque off on those motors (an arm joint goes limp: support the arm)
  sweep                         live hand-calibration view until Enter (exit 0 all covered, 3 some need a look)
  freeze [--force]              Freeze: the station centres each swept arc and writes the servo offsets
  snapshot --out FILE           save offsets and frozen ranges (for the restart / power-cycle checks)
  compare --ref FILE            check offsets and frozen ranges against a snapshot
  autocal-preflight             Auto Calibrate pre-flight (8 motors, IDs, torque off, no status flags, 10-13 V, mirroring off)
  autocal-run --log-dir DIR     pre-flight, ONE AutoCalibrate command, supervision; sends Stop when an abort rule trips
  autocal-stop                  send StopAutoCalibrate now (the station switches torque off: the arm goes limp)
  autocal-verify                frozen arcs vs URDF, Freeze presets, joint angles and tool point
  set-max-voltage --volts V     max-voltage limit (EEPROM 0x0E) with unlock/lock and read-back
  goal-to-present               goal := present position on every motor (removes stale goals before torque-on)

Never sends Reset Calibration. Auto Calibrate factory-resets each servo, which restores a 12.0 V max-voltage limit
that a 12.3-12.5 V supply trips: run it only on a station started with ST3215_IGNORE_VOLTAGE_ERROR=1 (setup-robot.sh
autocal does), then restore the limit with set-max-voltage.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import select
import sys
import time
import xml.etree.ElementTree as ET

from elrobot_ik import URDF_PATH
from elrobot_ik.station.client import StationClient
from elrobot_ik.station.commands import torque_command
from elrobot_ik.station.proto import st3215_pb2

STATION_URL = os.environ.get("STATION_URL", "ws://127.0.0.1:8889/api")
MOTORS = tuple(range(1, 9))
NAMES = {1: "J1 base yaw", 2: "J2 shoulder", 3: "J3 elbow", 4: "J4 elbow 2", 5: "J5 forearm roll",
         6: "J6 wrist pitch", 7: "J7 wrist roll", 8: "gripper"}
FOLLOWER_MIN_V = 10.0  # follower runs at 12 V; a leader arm reads 5-7.4 V
VOLT_MIN = 10.2        # stop condition: 85 % of 12 V
TEMP_MAX = 60          # stop condition, deg C
STATUS_BITS = {0: "voltage", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}
ARC_TOL_DEG = 5.0      # a joint counts as swept when its arc is within this of the URDF span
OFFSET_TOL_STEPS = 30  # a full sweep should reproduce the present offset within this (2.6 deg)
STEPS = 4096


# -- register decoding (addresses from software/drivers/st3215/src/protocol/memory.rs) --------------------

def _u16(s: bytes, a: int) -> int:
    return int.from_bytes(s[a:a + 2], "little")


def _pos(raw: int) -> int:
    if raw & 0x8000:
        return (STEPS - (raw & 0xFFF)) & 0xFFF
    return raw & 0xFFF


def decode(s: bytes) -> dict | None:
    if len(s) < 0x47:
        return None
    return {"pos": _pos(_u16(s, 0x38)), "goal": _pos(_u16(s, 0x2A)), "torque": s[0x28] != 0,
            "volt": s[0x3E] / 10, "temp": s[0x3F], "status": s[0x41],
            "offset": int.from_bytes(s[0x1F:0x21], "little", signed=True), "max_v": s[0x0E] / 10}


def status_names(bits: int) -> list[str]:
    return [n for b, n in STATUS_BITS.items() if bits & (1 << b)] or ([f"0x{bits:02x}"] if bits else [])


def arc_steps(lo: int, hi: int) -> int:
    return hi - lo if hi >= lo else (STEPS - lo) + hi


def midpoint(lo: int, hi: int) -> int:
    """St3215PortMeta::exec_get_midpoint."""
    if hi >= lo:
        return lo + (hi - lo) // 2
    return (lo + ((STEPS - lo) + hi) // 2) & 0xFFF


def freeze_offset(lo: int, hi: int) -> int:
    """St3215Port::freeze_calibration: the offset Freeze writes for a swept raw-frame range."""
    c = midpoint(lo, hi) - 2048
    if c > 2047:
        c -= STEPS
    elif c < -2047:
        c += STEPS
    return max(-2047, min(2047, c))


def wrap(d: int) -> int:
    return (d + 2048) % STEPS - 2048


def urdf_spans_deg() -> dict[int, float]:
    spans = {}
    for j in ET.parse(URDF_PATH).getroot().iter("joint"):
        name = j.get("name", "")
        if name.startswith("rev_motor_0") and len(name) == len("rev_motor_01"):
            lim = j.find("limit")
            spans[int(name[-1])] = math.degrees(float(lim.get("upper")) - float(lim.get("lower")))
    return spans


# -- station access ------------------------------------------------------------------------------------

async def connect(timeout: float = 8.0) -> StationClient:
    c = StationClient(STATION_URL)
    await c.start()
    if not await c.wait_connected(timeout):
        raise SystemExit(f"station not reachable at {STATION_URL} (is it running with --web?)")
    if not await c.wait_frame(timeout):
        raise SystemExit("station connected but publishes no motor state (is the arm's USB plugged in?)")
    return c


def follower(c: StationClient):
    """(serial, {motor id: MotorState}) of the one follower ElRobot bus, or raise."""
    if c.latest_frame is None:
        raise LookupError("no motor state yet")
    state = st3215_pb2.InferenceState.FromString(c.latest_frame)
    found = []
    for b in state.buses:
        motors = {m.id: m for m in b.motors}
        if tuple(sorted(motors)) != MOTORS:
            continue
        d1 = decode(bytes(motors[1].state))
        if d1 and d1["volt"] >= FOLLOWER_MIN_V:
            found.append((b.bus.serial_number, motors))
    want = os.environ.get("ARM_BUS")
    if want:
        found = [f for f in found if f[0] == want]
    if len(found) != 1:
        raise LookupError(f"expected one 12 V ElRobot bus with motors 1-8, found {[f[0] for f in found]} "
                          "(set ARM_BUS=<serial> to choose)")
    return found[0]


async def sample_rate(c: StationClient, serial: str, seconds: float = 1.0) -> dict[int, float]:
    seen: dict[int, set] = {i: set() for i in MOTORS}
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        try:
            _, motors = follower(c)
            for i, m in motors.items():
                seen[i].add(m.monotonic_stamp_ns)
        except LookupError:
            pass
        await asyncio.sleep(0.005)
    return {i: len(s) / seconds for i, s in seen.items()}


def health(motors) -> list[str]:
    out = []
    for i in MOTORS:
        d = decode(bytes(motors[i].state))
        if d is None:
            out.append(f"motor {i}: truncated state")
            continue
        if motors[i].HasField("error") and (motors[i].error.description or motors[i].error.kind):
            out.append(f"motor {i}: station error {motors[i].error.description or motors[i].error.kind}")
        if d["status"]:
            out.append(f"motor {i}: status {', '.join(status_names(d['status']))}")
        if d["volt"] < VOLT_MIN:
            out.append(f"motor {i}: supply {d['volt']:.1f} V (< {VOLT_MIN} V)")
        if d["temp"] > TEMP_MAX:
            out.append(f"motor {i}: {d['temp']} C (> {TEMP_MAX} C)")
    return out


# -- commands --------------------------------------------------------------------------------------------

async def cmd_wait_bus(a) -> int:
    t_end = time.monotonic() + a.timeout
    c = None
    while time.monotonic() < t_end:
        try:
            c = c or await connect(timeout=2.0)
            serial, _ = follower(c)
            if (c.frame_age_ms() or 1e9) < 500:
                print(f"bus {serial}: motors 1-8 present")
                return 0
        except (SystemExit, LookupError):
            pass
        await asyncio.sleep(0.5)
    print(f"no follower bus with motors 1-8 within {a.timeout:.0f} s (12 V on? USB plugged in?)")
    return 2


async def cmd_status(a) -> int:
    c = await connect()
    try:
        serial, motors = follower(c)
    except LookupError as e:
        print(e)
        return 2
    hz = await sample_rate(c, serial)
    serial, motors = follower(c)
    print(f"bus {serial}   station {STATION_URL}")
    print(f"  {'motor':<16} {'pos':>5} {'trq':>4} {'volt':>5} {'temp':>4} {'status':<12} {'offset':>6} "
          f"{'range':>11} {'frozen':>6} {'maxV':>5} {'Hz':>4}")
    for i in MOTORS:
        m = motors[i]
        d = decode(bytes(m.state))
        print(f"  {i} {NAMES[i]:<14} {d['pos']:>5} {('on' if d['torque'] else 'off'):>4} {d['volt']:>5.1f} {d['temp']:>4} "
              f"{(', '.join(status_names(d['status'])) or 'ok'):<12} {d['offset']:>6} {m.range_min:>5}-{m.range_max:<5} "
              f"{('yes' if m.range_freezed else 'no'):>6} {d['max_v']:>5.1f} {hz[i]:>4.0f}")
    problems = health(motors)
    slow = [i for i in MOTORS if hz[i] < 20]
    if slow:
        problems.append(f"motors {slow} report below 20 Hz")
    frozen = sum(motors[i].range_freezed for i in MOTORS)
    print(f"calibration: {'frozen (calibrated)' if frozen == 8 else 'NOT calibrated' if frozen == 0 else f'partial ({frozen}/8 frozen)'}")
    if problems:
        print("UNHEALTHY:\n  " + "\n  ".join(problems))
        return 1
    print("health: ok")
    return 0


async def cmd_calibrated(a) -> int:
    c = await connect()
    _, motors = follower(c)
    frozen = sum(motors[i].range_freezed and motors[i].range_min != motors[i].range_max for i in MOTORS)
    return 0 if frozen == 8 else 1 if frozen == 0 else 3


async def cmd_torqued(a) -> int:
    """Print the motors that have torque on, comma-separated (empty line when none)."""
    c = await connect()
    _, motors = follower(c)
    print(",".join(str(i) for i in MOTORS if decode(bytes(motors[i].state))["torque"]))
    return 0


async def cmd_torque_off(a) -> int:
    ids = [int(x) for x in a.motors.split(",")]
    c = await connect()
    serial, _ = follower(c)
    await c.send_commands([torque_command(serial, ids, False)])
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end:
        await asyncio.sleep(0.1)
        _, motors = follower(c)
        still = [i for i in ids if decode(bytes(motors[i].state))["torque"]]
        if not still:
            print(f"torque off on motors {ids}")
            return 0
    print(f"torque still on for motors {still}")
    return 1


def evaluate(motors, spans) -> list[dict]:
    rows = []
    for i in MOTORS:
        m = motors[i]
        d = decode(bytes(m.state))
        lo, hi = m.range_min, m.range_max
        arc = arc_steps(lo, hi) * 360 / STEPS
        span = spans[i]
        new_off = freeze_offset(lo, hi)
        delta = wrap(new_off - d["offset"])
        if m.range_freezed:
            state = "FROZEN"
        elif arc < 20:
            state = "not moved"
        elif arc < span - ARC_TOL_DEG:
            state = "sweeping"
        elif i != 8 and arc > span + 2 * ARC_TOL_DEG:  # the jaws' real stroke (~141 deg) exceeds the URDF's 126
            state = "CHECK: over"
        elif abs(delta) > OFFSET_TOL_STEPS:
            state = "CHECK: offset"
        else:
            state = "OK"
        rows.append({"motor": i, "pos": d["pos"], "raw": (d["pos"] + d["offset"]) % STEPS, "lo": lo, "hi": hi,
                     "arc": arc, "span": span, "new_off": new_off, "old_off": d["offset"], "delta": delta,
                     "state": state, "torque": d["torque"], "status": d["status"], "volt": d["volt"]})
    return rows


def render(rows, moving: dict[int, float], alerts: list[str]) -> str:
    now = time.monotonic()
    out = [f"{'joint':<17} {'pos':>5} {'swept range (raw)':>18} {'arc / URDF span':>17} {'offset now->freeze':>19}  state",
           "-" * 92]
    for r in rows:
        mv = "  << moving" if now - moving.get(r["motor"], -99) < 1.0 else ""
        out.append(f"{r['motor']} {NAMES[r['motor']]:<15} {r['pos']:>5} {r['lo']:>8} - {r['hi']:<6}{'w' if r['lo'] > r['hi'] else ' '} "
                   f"{r['arc']:>6.1f} / {r['span']:>5.1f} deg {r['old_off']:>7} -> {r['new_off']:<6} "
                   f"({r['delta'] * 360 / STEPS:+.1f} deg)  {r['state']}{mv}")
    out += [f"!! {x}" for x in alerts]
    return "\n".join(out)


async def cmd_sweep(a) -> int:
    c = await connect()
    spans = urdf_spans_deg()
    tty = sys.stdout.isatty()
    last_pos: dict[int, int] = {}
    moving: dict[int, float] = {}
    rows: list[dict] = []
    try:
        while True:
            try:
                _, motors = follower(c)
            except LookupError as e:
                print(f"!! {e}")
                await asyncio.sleep(0.5)
                continue
            rows = evaluate(motors, spans)
            alerts = []
            for r in rows:
                if r["torque"]:
                    alerts.append(f"TORQUE ON for motor {r['motor']}: it fights your hand and Freeze will refuse; "
                                  "press ENTER and let the script switch it off")
                if r["status"]:
                    alerts.append(f"motor {r['motor']} status {', '.join(status_names(r['status']))}")
                if r["volt"] < VOLT_MIN:
                    alerts.append(f"motor {r['motor']} supply {r['volt']:.1f} V")
                if r["motor"] in last_pos and abs(wrap(r["pos"] - last_pos[r["motor"]])) > 2:
                    moving[r["motor"]] = time.monotonic()
                last_pos[r["motor"]] = r["pos"]
            done = sum(r["state"] in ("OK", "FROZEN") for r in rows)
            text = render(rows, moving, alerts)
            if tty:
                sys.stdout.write("\033[H\033[J")
                print(f"HAND CALIBRATION  {time.strftime('%H:%M:%S')}   {done}/8 joints covered\n"
                      "Move ONE joint at a time, slowly, from end stop to end stop (both ends), supporting the arm.\n"
                      "Gently touch each stop; do not force it. Press ENTER when all show OK (or to stop).\n")
                print(text, flush=True)
                await asyncio.sleep(0.3)  # keep the event loop free: the station client reads frames meanwhile
                if select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.readline()
                    break
            else:
                print(time.strftime("%H:%M:%S"), f"{done}/8 covered")
                print(text, flush=True)
                if a.once:
                    break
                await asyncio.sleep(2.0)
    except KeyboardInterrupt:
        pass
    print()
    need = [r for r in rows if r["state"] not in ("OK", "FROZEN")]
    for r in need:
        print(f"  {NAMES[r['motor']]}: {r['state']} (arc {r['arc']:.1f} of {r['span']:.1f} deg, "
              f"offset change {r['delta'] * 360 / STEPS:+.1f} deg)")
    return 0 if not need else 3


async def cmd_freeze(a) -> int:
    c = await connect()
    serial, motors = follower(c)
    if any(motors[i].range_freezed for i in MOTORS):
        print("already frozen: to recalibrate, start the station with a fresh station_data (setup-robot.sh does this)")
        return 1
    torque = [i for i in MOTORS if decode(bytes(motors[i].state))["torque"]]
    if torque:
        print(f"torque is ON for motors {torque}: a new offset would make them jump. Run torque-off first.")
        return 1
    if bad := health(motors):
        print("not freezing, servo problems:\n  " + "\n  ".join(bad))
        return 1
    rows = evaluate(motors, urdf_spans_deg())
    need = [r for r in rows if r["state"] != "OK"]
    if need and not a.force:
        print("not freezing, these joints need a look (use --force to freeze anyway):")
        for r in need:
            print(f"  {NAMES[r['motor']]}: {r['state']}")
        return 3
    predicted = {r["motor"]: r["new_off"] for r in rows}
    cmd = st3215_pb2.Command(target_bus_serial=serial)
    cmd.freeze_calibration.freeze = True
    await c.send_commands([cmd])
    print("Freeze sent; waiting for the station...")
    t_end = time.monotonic() + 20.0
    ok = False
    while time.monotonic() < t_end:
        await asyncio.sleep(0.5)
        _, motors = follower(c)
        frozen = all(motors[i].range_freezed for i in MOTORS)
        offsets = {i: decode(bytes(motors[i].state))["offset"] for i in MOTORS}
        if frozen and all(abs(wrap(offsets[i] - predicted[i])) <= 1 for i in MOTORS):
            ok = True
            break
    print(f"  {'joint':<17} {'old offset':>10} {'new offset':>10} {'predicted':>9} {'frozen range':>14} {'arc deg':>8}")
    for r in rows:
        i, m = r["motor"], motors[r["motor"]]
        new = decode(bytes(m.state))["offset"]
        print(f"  {i} {NAMES[i]:<15} {r['old_off']:>10} {new:>10} {predicted[i]:>9} {m.range_min:>6}-{m.range_max:<6} "
              f"{arc_steps(m.range_min, m.range_max) * 360 / STEPS:>8.1f}  {'frozen' if m.range_freezed else 'NOT frozen'}")
    print("calibration frozen" if ok else "FREEZE DID NOT COMPLETE AS PREDICTED: do not move the arm; check the station log")
    return 0 if ok else 1


async def cmd_snapshot(a) -> int:
    c = await connect()
    serial, motors = follower(c)
    snap = {"bus": serial, "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "motors": {str(i): {"offset": decode(bytes(motors[i].state))["offset"], "range_min": motors[i].range_min,
                                "range_max": motors[i].range_max, "frozen": motors[i].range_freezed,
                                "pos": decode(bytes(motors[i].state))["pos"]} for i in MOTORS}}
    with open(a.out, "w") as f:
        json.dump(snap, f, indent=1)
    print(f"saved {a.out}")
    return 0


async def cmd_compare(a) -> int:
    with open(a.ref) as f:
        ref = json.load(f)
    c = await connect()
    serial, motors = follower(c)
    problems = []
    if serial != ref["bus"]:
        problems.append(f"bus {serial} != {ref['bus']}")
    for i in MOTORS:
        r, m = ref["motors"][str(i)], motors[i]
        d = decode(bytes(m.state))
        if d["offset"] != r["offset"]:
            problems.append(f"motor {i}: offset {d['offset']} (was {r['offset']}): the servo lost its calibration")
        if not m.range_freezed or (m.range_min, m.range_max) != (r["range_min"], r["range_max"]):
            problems.append(f"motor {i}: range {m.range_min}-{m.range_max} frozen={m.range_freezed} "
                            f"(was {r['range_min']}-{r['range_max']}): station_data did not reload it")
        lo, hi = m.range_min, m.range_max
        inside = lo <= d["pos"] <= hi if lo <= hi else (d["pos"] >= lo or d["pos"] <= hi)
        if not inside:
            problems.append(f"motor {i}: position {d['pos']} outside its calibrated range {lo}-{hi}")
    if problems:
        print("MISMATCH:\n  " + "\n  ".join(problems))
        return 1
    print("offsets and frozen ranges match; every joint is inside its calibrated range")
    return 0


# -- Auto Calibrate (ported from ~/normacore-station/tools/elrobot_autocal.py, hardware-run 2026-12-05) --------

AC_NAMES = {0: "IDLE", 1: "IN_PROGRESS", 2: "DONE", 3: "FAILED", 4: "STOPPED"}
AC_TEMP_ABORT_C = 65
AC_VOLT_MIN = 10.0
AC_VOLT_MIN_S = 1.0
AC_STUCK_S = 90.0
AC_MISSING_S = 3.0   # the station pauses polling while calibrator commands run; 3 s avoids a false Stop
AC_DEBOUNCE_S = 0.75  # one corrupted sample (seen: 33 -> 73 -> 33 C) must not stop the arm
ADDR_LOCK, ADDR_MAX_VOLT = 0x37, 0x0E
# Raw encoder positions (present + offset, independent of the offsets) at the start of the proven run
# (~/normacore-station/calibration/autocal-20261205-035411.csv, first row): the arm folded in its rest pose. The
# routine's moves are relative (find a stop, then shift by fixed steps), so it is only proven from this pose.
AC_START_RAW = {1: 678, 2: 3949, 3: 3797, 4: 626, 6: 675}
AC_START_TOL = 150  # steps (13 deg); the 02:14 reading on 12-06 was within 95


def bus_by_serial(c: StationClient, serial: str):
    """(bus message, {id: MotorState}) of this serial from the latest frame, or (None, {})."""
    if c.latest_frame is None:
        return None, {}
    for b in st3215_pb2.InferenceState.FromString(c.latest_frame).buses:
        if b.bus.serial_number == serial:
            return b, {m.id: m for m in b.motors if len(m.state) >= 0x47}
    return None, {}


def autocal_state(bus) -> tuple[int, int, int, str, str]:
    if bus is None or not bus.HasField("auto_calibration"):
        return 0, 0, 0, "", ""
    a = bus.auto_calibration
    return a.status, a.current_step, a.total_steps, a.current_phase, a.error_message


async def mirroring_active(c: StationClient) -> tuple[list[str], str]:
    """(active mirrorings, how we know)."""
    from elrobot_ik.station.client import StationError
    from elrobot_ik.station.proto import mirroring_pb2
    try:
        entries = await c.read_tail("inference/mirroring", 1, timeout_s=2.0)
    except (StationError, asyncio.TimeoutError) as e:
        return [], f"mirroring queue not readable ({type(e).__name__})"
    if not entries:
        return [], "mirroring queue empty: nothing ever mirrored"
    st = mirroring_pb2.RxEnvelope.FromString(entries[-1][1]).state
    return [str(m).replace("\n", " ")[:80] for m in st.mirroring], "latest mirroring state read"


async def autocal_preflight(c: StationClient) -> tuple[bool, str]:
    serial, _ = follower(c)
    await asyncio.sleep(1.0)
    bus, motors = bus_by_serial(c, serial)
    problems = []
    if tuple(sorted(motors)) != MOTORS:
        problems.append(f"motors seen {sorted(motors)}")
    n_buses = len(st3215_pb2.InferenceState.FromString(c.latest_frame).buses)
    print(f"follower {serial}: motors {sorted(motors)}; ST3215 buses on the station: {n_buses}")
    for i in sorted(motors):
        r = bytes(motors[i].state)
        off = int.from_bytes(r[0x1F:0x21], "little", signed=True)
        raw = (_pos(_u16(r, 0x38)) + off) % STEPS
        ref = AC_START_RAW.get(i)
        d = wrap(raw - ref) if ref is not None else None
        print(f"  m{i}: pos {_pos(_u16(r, 0x38)):4d}  offset {off:+5d}  raw {raw:4d}"
              + (f" (start pose {ref:4d}, {d:+5d})" if ref is not None else "                         ")
              + f"  {r[0x3E] / 10:4.1f} V  {r[0x3F]} C  torque {r[0x28]}  status 0x{r[0x41]:02x}  max V {r[0x0E] / 10:.1f}")
        if d is not None and abs(d) > AC_START_TOL and os.environ.get("AUTOCAL_ANY_POSE") != "1":
            problems.append(f"m{i} is {d * 360 / STEPS:+.0f} deg from the proven start pose: fold the arm into its rest pose")
        if r[0x05] != i:
            problems.append(f"m{i} id register {r[0x05]}")
        if r[0x28]:
            problems.append(f"m{i} torque is ON")
        if r[0x41] & ~0x01:
            problems.append(f"m{i} status 0x{r[0x41]:02x} ({', '.join(status_names(r[0x41] & ~0x01))})")
        if r[0x3F] >= 45:
            problems.append(f"m{i} already {r[0x3F]} C")
        if not 10.0 <= r[0x3E] / 10 <= 13.0:
            problems.append(f"m{i} supply {r[0x3E] / 10} V")
    if autocal_state(bus)[0] == 1:
        problems.append("an auto-calibration is already in progress")
    active, how = await mirroring_active(c)
    if active:
        problems.append(f"mirroring active: {active}")
    else:
        print(f"mirroring: off ({how}" + ("; only one bus on the station, so nothing to mirror from)" if n_buses == 1 else ")"))
        if n_buses > 1 and "not readable" in how:
            problems.append("mirroring state unknown with more than one bus on the station")
    print("PRE-FLIGHT:", "PASS" if not problems else "FAIL: " + "; ".join(problems))
    return not problems, serial


async def cmd_autocal_preflight(a) -> int:
    c = await connect()
    ok, _ = await autocal_preflight(c)
    return 0 if ok else 1


async def send_stop(c: StationClient, serial: str) -> None:
    cmd = st3215_pb2.Command(target_bus_serial=serial)
    cmd.stop_auto_calibrate.stop = True
    await c.send_commands([cmd])


async def cmd_autocal_stop(a) -> int:
    c = await connect()
    serial, _ = follower(c)
    await send_stop(c, serial)
    print(f"StopAutoCalibrate sent to {serial} (the station switches torque off: the arm goes limp)")
    return 0


async def cmd_autocal_run(a) -> int:
    import csv
    import signal
    c = await connect()
    ok, serial = await autocal_preflight(c)
    if not ok:
        return 1
    interrupted = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, interrupted.set)
    os.makedirs(a.log_dir, exist_ok=True)
    path = os.path.join(a.log_dir, f"autocal-{time.strftime('%Y%m%d-%H%M%S')}.csv")
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "status", "step", "phase"] + [f"m{m}_{k}" for m in MOTORS for k in ("pos", "cur", "temp", "volt", "torque", "st")])
    cmd = st3215_pb2.Command(target_bus_serial=serial)
    cmd.auto_calibrate.calibrate = True
    await c.send_commands([cmd])
    print(f"\nAutoCalibrate sent to {serial}; log {path}", flush=True)
    t0 = time.monotonic()
    seen_at = {i: t0 for i in MOTORS}
    last_step, last_progress, last_print = (-1, ""), t0, 0.0
    low_since, hot_since, disconnected_since = None, {}, None
    reason = None
    status = 0
    started = False  # a terminal status only counts after IN_PROGRESS was seen (a station that already ran one reports DONE)
    last: dict[int, bytes] = {}
    while True:
        await asyncio.sleep(0.25)
        now = time.monotonic()
        if interrupted.is_set():
            reason = "operator interrupt"
            break
        if not c.connected:
            disconnected_since = disconnected_since or now
            if now - disconnected_since > 1.0:
                print("\n!!! station connection lost: cannot send Stop. SWITCH THE 12 V OFF if the arm is still moving.")
                f.close()
                return 9
            continue
        disconnected_since = None
        bus, motors = bus_by_serial(c, serial)
        fresh = (c.frame_age_ms() or 1e9) < 500
        for i, m in motors.items():
            if fresh:
                seen_at[i] = now
            last[i] = bytes(m.state)
        status, step, total, phase, err = autocal_state(bus)
        started = started or status == 1
        row = [round(now - t0, 2), AC_NAMES.get(status, status), step, phase]
        hot, overheat, vmin = [], [], 99.0
        for i in MOTORS:
            r = last.get(i, b"\0" * 0x47)
            row += [_pos(_u16(r, 0x38)), _u16(r, 0x45), r[0x3F], r[0x3E] / 10, r[0x28], r[0x41]]
            if r[0x3F] >= AC_TEMP_ABORT_C or r[0x41] & 0x04:
                since = hot_since.setdefault(i, now)
                if now - since >= AC_DEBOUNCE_S:
                    (overheat if r[0x41] & 0x04 else hot).append((i, r[0x3F]))
                elif since == now:
                    print(f"   (watching m{i}: {r[0x3F]} C, status 0x{r[0x41]:02x}; stops if it lasts {AC_DEBOUNCE_S} s)", flush=True)
            else:
                hot_since.pop(i, None)
            if r[0x3E]:
                vmin = min(vmin, r[0x3E] / 10)
            if now - seen_at[i] > AC_MISSING_S:
                reason = f"motor {i} missing for > {AC_MISSING_S:.0f} s"
        w.writerow(row)
        if (step, phase) != last_step:
            last_step, last_progress = (step, phase), now
            print(f"[{now - t0:6.1f}s] step {step}/{total}: {phase}", flush=True)
        if now - last_print > 5.0:
            last_print = now
            print("   pos/temp " + " ".join(f"m{i}:{row[4 + 6 * (i - 1)]}/{row[6 + 6 * (i - 1)]}C" for i in MOTORS)
                  + f"  min {vmin:.1f} V", flush=True)
        if hot:
            reason = f"temperature >= {AC_TEMP_ABORT_C} C on {hot}"
        if overheat:
            reason = f"overheat status on {overheat}"
        low_since = (low_since or now) if vmin < AC_VOLT_MIN else None
        if low_since and now - low_since > AC_VOLT_MIN_S:
            reason = f"supply below {AC_VOLT_MIN} V for > {AC_VOLT_MIN_S:.0f} s ({vmin} V)"
        if status == 1 and now - last_progress > AC_STUCK_S:
            reason = f"no progress for {AC_STUCK_S:.0f} s at step {step} ({phase})"
        if reason:
            break
        if started and status in (2, 3, 4):
            print(f"\nauto-calibration ended: {AC_NAMES[status]} {err!r} after {now - t0:.0f} s", flush=True)
            break
        if not started and now - t0 > 10:
            reason = f"calibration never reported IN_PROGRESS within 10 s (status {AC_NAMES.get(status, status)})"
            break
    if reason:
        print(f"\n!!! STOP: {reason} -> sending StopAutoCalibrate (the arm goes limp)", flush=True)
        await send_stop(c, serial)
        await asyncio.sleep(1.5)
        f.close()
        return 2
    if status != 2:
        f.close()
        return 4
    frozen = False
    for _ in range(60):  # the routine freezes itself on success
        await asyncio.sleep(0.5)
        _, motors = bus_by_serial(c, serial)
        if len(motors) == 8 and all(m.range_freezed for m in motors.values()):
            frozen = True
            break
    f.close()
    print(f"calibration frozen on all 8 motors: {frozen}")
    return 0 if frozen else 3


async def cmd_autocal_verify(a) -> int:
    from elrobot_ik.calibration.mapper import MotorMapper
    from elrobot_ik.kinematics.model import ElrobotModel
    from elrobot_ik.station.arms import BusSnapshot, MotorSnapshot
    c = await connect()
    serial, motors = follower(c)
    spans = urdf_spans_deg()
    ok = True
    snaps = []
    print("  m  frozen  range          arc / URDF deg   P/I/D   maxTorq protCur ovld lock  offset trq status maxV temp")
    for i in MOTORS:
        m, r = motors[i], bytes(motors[i].state)
        arc = arc_steps(m.range_min, m.range_max) * 360 / STEPS
        good = (r[0x05] == i and m.range_freezed and abs(arc - spans[i]) <= 10 and (r[0x15], r[0x17], r[0x16]) == (16, 0, 0)
                and _u16(r, 0x10) == 500 and _u16(r, 0x1C) == 500 and r[0x24] == 25 and r[0x37] == 1 and not (r[0x41] & ~0x01))
        ok &= good
        print(f"  {i}  {int(m.range_freezed)}      {m.range_min:>4}-{m.range_max:<4}  {arc:6.1f} / {spans[i]:6.1f}  "
              f"{r[0x15]}/{r[0x17]}/{r[0x16]}  {_u16(r, 0x10):5d}  {_u16(r, 0x1C):5d}  {r[0x24]:3d}   {r[0x37]}  "
              f"{int.from_bytes(r[0x1F:0x21], 'little', signed=True):+6d}  {r[0x28]}   0x{r[0x41]:02x}  {r[0x0E] / 10:4.1f} {r[0x3F]}  "
              f"{'OK' if good else 'CHECK'}")
        snaps.append(MotorSnapshot(id=i, steps=_pos(_u16(r, 0x38)), range_min=m.range_min, range_max=m.range_max,
                                   range_frozen=m.range_freezed, voltage_v=r[0x3E] / 10, torque_enabled=bool(r[0x28])))
    model = ElrobotModel()
    mapper = MotorMapper(model.joint_limits)
    bs = BusSnapshot(serial=serial, motors=tuple(snaps))
    if mapper.is_calibrated(bs):
        ang = mapper.bus_angles(bs)
        T = model.fk(ang)
        print("joint angles: " + "  ".join(f"J{k + 1} {math.degrees(x):+6.1f}" for k, x in enumerate(ang[:7]))
              + f"  gripper {math.degrees(ang[7]):5.1f} deg")
        print(f"tool point: x {T[0, 3] * 100:+.1f} y {T[1, 3] * 100:+.1f} z {T[2, 3] * 100:+.1f} cm")
    else:
        print("arm API mapper: NOT calibrated:", mapper.uncalibrated_motors(bs))
        ok = False
    model.close()
    print("VERIFY:", "PASS" if ok else "CHECK")
    return 0 if ok else 3


async def sample(c: StationClient, serial: str, seconds: float) -> tuple[dict[int, bytes], dict[int, int], dict[int, int]]:
    """Latest state per motor, samples and over-voltage-bit samples per motor over the window."""
    stamps, n, ov, full = {}, {}, {}, {}
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        _, motors = bus_by_serial(c, serial)
        for i, m in motors.items():
            if stamps.get(i) == m.monotonic_stamp_ns:
                continue
            stamps[i] = m.monotonic_stamp_ns
            r = bytes(m.state)
            full[i] = r
            n[i] = n.get(i, 0) + 1
            ov[i] = ov.get(i, 0) + (r[0x41] & 0x01)
        await asyncio.sleep(0.01)
    return full, n, ov


def voltage_table(full, n, ov, title: str) -> None:
    print(f"\n{title}\n  m  torque lock maxV  supply status  over-voltage samples")
    for i in MOTORS:
        r = full.get(i)
        print(f"  {i}  NO DATA" if r is None else
              f"  {i}    {r[0x28]}     {r[0x37]}   {r[0x0E] / 10:4.1f}  {r[0x3E] / 10:4.1f}   0x{r[0x41]:02x}   {ov.get(i, 0)}/{n.get(i, 0)}")


async def cmd_set_max_voltage(a) -> int:
    """Max-voltage limit (EEPROM 0x0E) on the follower, with unlock/lock and read-back. Writes only the Lock register
    (RAM 0x37) and 0x0E: no position, torque, ID, baud, offset or gain register."""
    from elrobot_ik.station.commands import sync_write
    new = int(round(a.volts * 10))
    if not 120 <= new <= 140:
        print("refusing: the limit must be 12.0-14.0 V")
        return 1
    c = await connect()
    serial, _ = follower(c)
    full, n, ov = await sample(c, serial, 2.0)
    voltage_table(full, n, ov, f"BEFORE (bus {serial})")
    problems = [f"motor {i}: id register {full[i][0x05]}" for i in full if full[i][0x05] != i]
    problems += [f"motor {i}: status 0x{full[i][0x41]:02x} beyond voltage" for i in full if full[i][0x41] & ~0x01]
    if sorted(full) != list(MOTORS):
        problems.append(f"motors seen {sorted(full)}")
    if problems:
        print("PRE-CHECK FAILED, nothing written:", problems)
        return 1
    writes = lambda v: [(i, v) for i in MOTORS]  # noqa: E731

    async def relock():
        await c.send_commands([sync_write(serial, ADDR_LOCK, writes(b"\x01"))])

    print(f"\n1. unlock EEPROM, write max voltage {new / 10:.1f} V (sync writes)")
    await c.send_commands([sync_write(serial, ADDR_LOCK, writes(b"\x00")), sync_write(serial, ADDR_MAX_VOLT, writes(bytes([new])))])
    await asyncio.sleep(1.0)
    full, n, ov = await sample(c, serial, 3.0)
    voltage_table(full, n, ov, "2. AFTER WRITE (live over-voltage bit must clear)")
    if sorted(full) != list(MOTORS) or any(ov.get(i, 0) > 0.05 * max(n.get(i, 1), 1) for i in MOTORS):
        print("over-voltage bit did not clear -> re-locking EEPROM and stopping")
        await relock()
        return 2
    print("\n3. same value again via reg_write + action per motor (refreshes the station's EEPROM copy for read-back)")
    pack = []
    for i in MOTORS:
        rw = st3215_pb2.Command(target_bus_serial=serial)
        rw.reg_write.motor_id, rw.reg_write.address, rw.reg_write.value = i, ADDR_MAX_VOLT, bytes([new])
        ac = st3215_pb2.Command(target_bus_serial=serial)
        ac.action.motor_id = i
        pack += [rw, ac]
    await c.send_commands(pack)
    await asyncio.sleep(1.0)
    print("4. lock EEPROM")
    await relock()
    await asyncio.sleep(1.0)
    full, n, ov = await sample(c, serial, 3.0)
    voltage_table(full, n, ov, "5. READ-BACK")
    ok = (sorted(full) == list(MOTORS) and all(full[i][0x0E] == new and full[i][0x37] == 1 and full[i][0x05] == i for i in MOTORS)
          and all(ov.get(i, 0) <= 0.05 * max(n.get(i, 1), 1) for i in MOTORS))
    print(f"\nRESULT: {'PASS' if ok else 'CHECK'} (max voltage {new / 10:.1f} V stored and read back, EEPROM locked, IDs 1-8)")
    return 0 if ok else 3


async def cmd_set_protection(a) -> int:
    """Overload protection of the ARM joints (1-7; not the gripper): Protection Torque (EEPROM 0x22, the output a
    servo limits itself to once overloaded) and Overload Torque (0x24, the threshold that trips it), both in %, with
    unlock/lock and read-back. Operator 2026-12-06: 20 % left J2 unable to lift the stretched-out arm -> 40 %.
    Note: freezing the calibration rewrites 0x24 to the driver default (25)."""
    from elrobot_ik.station.commands import sync_write
    cap, thr = int(a.cap), int(a.threshold)
    if not (20 <= cap <= 60 and 20 <= thr <= 60):
        print("refusing: cap and threshold must be 20-60 %")
        return 1
    joints = [i for i in MOTORS if i != 8]
    c = await connect()
    serial, _ = follower(c)
    full, n, ov = await sample(c, serial, 1.5)
    print("BEFORE: " + ", ".join(f"m{i} cap {full[i][0x22]} thr {full[i][0x24]} time {full[i][0x23]}" for i in joints if i in full))
    writes = lambda v: [(i, v) for i in joints]  # noqa: E731
    await c.send_commands([sync_write(serial, ADDR_LOCK, writes(b"\x00")),
                           sync_write(serial, 0x22, writes(bytes([cap]))), sync_write(serial, 0x24, writes(bytes([thr])))])
    await asyncio.sleep(0.5)
    pack = []
    for i in joints:  # reg_write + action: refreshes the station's EEPROM copy for the read-back
        for addr, val in ((0x22, cap), (0x24, thr)):
            rw = st3215_pb2.Command(target_bus_serial=serial)
            rw.reg_write.motor_id, rw.reg_write.address, rw.reg_write.value = i, addr, bytes([val])
            ac = st3215_pb2.Command(target_bus_serial=serial)
            ac.action.motor_id = i
            pack += [rw, ac]
    await c.send_commands(pack)
    await asyncio.sleep(0.8)
    await c.send_commands([sync_write(serial, ADDR_LOCK, writes(b"\x01"))])
    await asyncio.sleep(1.0)
    full, n, ov = await sample(c, serial, 2.0)
    print("AFTER:  " + ", ".join(f"m{i} cap {full[i][0x22]} thr {full[i][0x24]} lock {full[i][0x37]} status 0x{full[i][0x41]:02x}" for i in joints if i in full))
    ok = all(full[i][0x22] == cap and full[i][0x24] == thr and full[i][0x37] == 1 for i in joints if i in full) and all(i in full for i in joints)
    print(f"RESULT: {'PASS' if ok else 'CHECK'} (protection cap {cap} %, threshold {thr} %, EEPROM locked)")
    return 0 if ok else 3


async def cmd_goal_to_present(a) -> int:
    """goal := present position on every motor, then the previous torque state is restored. No motion either way.
    Removes stale goal registers (0 after a Freeze/reset) that a later torque-on would drive towards.
    Measured 2026-12-06 03:10: on these ST3215s a goal write SWITCHES TORQUE ON (all 8 went False -> True, nothing
    moved, loads 0 %), hence the torque-off afterwards for motors that were limp."""
    from elrobot_ik.station.commands import goal_command, torque_command
    c = await connect()
    serial, motors = follower(c)
    before = {i: decode(bytes(motors[i].state)) for i in MOTORS}
    goals = {i: before[i]["pos"] for i in MOTORS}
    print("  m   pos  goal before -> after   torque")
    await c.send_commands([goal_command(serial, goals)])
    limp = [i for i in MOTORS if not before[i]["torque"]]
    if limp:
        await asyncio.sleep(0.2)
        await c.send_commands([torque_command(serial, limp, False)])
    await asyncio.sleep(0.5)
    _, motors = follower(c)
    after = {i: decode(bytes(motors[i].state)) for i in MOTORS}
    ok = True
    for i in MOTORS:
        moved = abs(wrap(after[i]["pos"] - before[i]["pos"]))
        good = abs(wrap(after[i]["goal"] - goals[i])) <= 2 and moved <= 5 and after[i]["torque"] == before[i]["torque"]
        ok &= good
        print(f"  {i} {after[i]['pos']:5d}  {before[i]['goal']:5d} -> {after[i]['goal']:5d}    {before[i]['torque']}->{after[i]['torque']}"
              f"  moved {moved} {'' if good else 'CHECK'}")
    print("goal registers = present positions" if ok else "CHECK the rows above")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wait-bus")
    w.add_argument("--timeout", type=float, default=30.0)
    sub.add_parser("status")
    sub.add_parser("calibrated")
    sub.add_parser("torqued")
    t = sub.add_parser("torque-off")
    t.add_argument("--motors", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--once", action="store_true", help="print one table and exit (no terminal)")
    f = sub.add_parser("freeze")
    f.add_argument("--force", action="store_true")
    sn = sub.add_parser("snapshot")
    sn.add_argument("--out", required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("--ref", required=True)
    sub.add_parser("autocal-preflight")
    ar = sub.add_parser("autocal-run")
    ar.add_argument("--log-dir", required=True)
    sub.add_parser("autocal-stop")
    sub.add_parser("autocal-verify")
    sub.add_parser("goal-to-present")
    sp = sub.add_parser("set-protection")
    sp.add_argument("--cap", type=int, default=40)
    sp.add_argument("--threshold", type=int, default=40)
    mv = sub.add_parser("set-max-voltage")
    mv.add_argument("--volts", type=float, required=True)
    a = p.parse_args()
    fn = {"wait-bus": cmd_wait_bus, "status": cmd_status, "calibrated": cmd_calibrated, "torqued": cmd_torqued, "torque-off": cmd_torque_off,
          "sweep": cmd_sweep, "freeze": cmd_freeze, "snapshot": cmd_snapshot, "compare": cmd_compare,
          "autocal-preflight": cmd_autocal_preflight, "autocal-run": cmd_autocal_run, "autocal-stop": cmd_autocal_stop,
          "autocal-verify": cmd_autocal_verify, "set-max-voltage": cmd_set_max_voltage,
          "goal-to-present": cmd_goal_to_present, "set-protection": cmd_set_protection}[a.cmd]
    try:
        return asyncio.run(fn(a))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
