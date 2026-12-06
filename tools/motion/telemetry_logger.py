"""Motion telemetry logger and stop-condition watchdog for the ElRobot follower.

Reads the station (never writes to it). Logs every station frame (~50 Hz) and every command the station receives
to logs/motion/<YYYYmmdd-HHMMSS>.jsonl in the format of docs/motion/TELEMETRY.md (v1). With --hold-on-stop, a
tripped stop rule makes it ask the arm API to HOLD (every goal := present position, torque stays on).

    uv run --project software/station/examples/elrobot-ik-api python tools/motion/telemetry_logger.py \
        [--seconds N] [--hold-on-stop] [--note TEXT] [--out FILE]

Stop rules (the lead's safety protocol; values in Rules, see --help):
Every per-motor rule needs N=3 consecutive DISTINCT samples of that motor (60 ms at 50 Hz): the far servos report
isolated outliers in their voltage/temperature registers (baseline 12-06 03:05: J7/gripper 0.5-1 % of samples,
e.g. 10.4 V or 46 C between steady 12.3 V / 32 C readings), which must not stop the arm.
  voltage   any servo below 10.2 V
  temperature  any servo above 60 C
  status    any bit in the servo status register 0x41 (voltage, angle sensor, overheat, overcurrent, overload)
  comm      no new station frame for > --gap-ms (baseline: max 28 ms, p99 18 ms), or station errors on a motor
  torque_off  a motor that held torque reads torque off without a torque-off command seen in between (collapse)
Tracking error needs the executor's reference trajectory and is enforced there, not here.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from elrobot_ik.station.client import StationClient, StationError
from elrobot_ik.station.proto import commands_pb2, drivers_pb2, st3215_pb2

REPO = Path(__file__).resolve().parents[2]
MOTORS = tuple(range(1, 9))
CMD_KINDS = ("sync_write", "write", "reg_write", "action", "reset", "reset_calibration", "freeze_calibration",
             "auto_calibrate", "stop_auto_calibrate")


def _u16(s: bytes, a: int) -> int:
    return int.from_bytes(s[a:a + 2], "little")


def _signed(raw: int, bit: int) -> int:
    return -(raw & ((1 << bit) - 1)) if raw & (1 << bit) else raw


def _pos(raw: int) -> int:
    return (4096 - (raw & 0xFFF)) & 0xFFF if raw & 0x8000 else raw & 0xFFF


def decode_motor(m) -> dict:
    s = bytes(m.state)
    err = None
    if m.HasField("error") and (m.error.description or m.error.kind):
        err = m.error.description or st3215_pb2.ST3215Error.ST3215ErrorKind.Name(m.error.kind)
    if len(s) < 0x47:
        return {"id": m.id, "err": err or "truncated", "stamp_ns": m.monotonic_stamp_ns}
    return {"id": m.id, "pos": _pos(_u16(s, 0x38)), "goal": _pos(_u16(s, 0x2A)), "speed": _signed(_u16(s, 0x3A), 15),
            "load": _signed(_u16(s, 0x3C), 10), "current": _signed(_u16(s, 0x45), 15), "volt": s[0x3E] / 10,
            "temp": s[0x3F], "status": s[0x41], "torque": int(s[0x28] != 0), "moving": s[0x42],
            "stamp_ns": m.monotonic_stamp_ns, "err": err}


def decode_commands(data: bytes) -> list[dict]:
    """StationCommandsPack -> cmd records (st3215 commands decoded, others by type)."""
    out = []
    pack = commands_pb2.StationCommandsPack.FromString(data)
    for dc in pack.commands:
        if dc.type != drivers_pb2.STC_ST3215_COMMAND:
            out.append({"kind": drivers_pb2.StationCommandType.Name(dc.type).lower(), "address": None, "motors": {}})
            continue
        c = st3215_pb2.Command.FromString(dc.body)
        kind = next((k for k in CMD_KINDS if c.HasField(k)), "unknown")
        rec = {"kind": kind, "bus": c.target_bus_serial, "address": None, "motors": {}}
        if kind == "sync_write":
            rec["address"] = c.sync_write.address
            rec["motors"] = {str(w.motor_id): int.from_bytes(w.value, "little") for w in c.sync_write.motors}
        elif kind in ("write", "reg_write"):
            sub = getattr(c, kind)
            rec["address"] = sub.address
            rec["motors"] = {str(sub.motor_id): int.from_bytes(sub.value, "little")}
        elif kind == "action":
            rec["motors"] = {str(c.action.motor_id): None}
        out.append(rec)
    return out


@dataclass
class Rules:
    volt_min: float = 10.2
    temp_max: int = 60
    gap_ms: float = 100.0
    samples: int = 3  # consecutive distinct samples of one motor before a per-motor rule trips


@dataclass
class Watchdog:
    """Pure stop-rule evaluation: feed() one frame's motors, get the violations it trips (each rule latches per motor
    until it clears, so a held violation is reported once)."""
    rules: Rules = field(default_factory=Rules)
    counts: dict = field(default_factory=dict)   # (rule, motor) -> consecutive bad samples
    last_stamp: dict = field(default_factory=dict)
    torque_held: dict = field(default_factory=dict)
    drop_at: dict = field(default_factory=dict)  # motor -> time its torque first read off while held
    torque_off_cmd_at: float = -1e9
    active: set = field(default_factory=set)

    def note_command(self, rec: dict, t: float) -> None:
        if rec.get("kind") in ("sync_write", "write", "reg_write") and rec.get("address") == 0x28 \
                and any(v == 0 for v in rec.get("motors", {}).values()):
            self.torque_off_cmd_at = t
        if rec.get("kind") in ("stop_auto_calibrate", "auto_calibrate", "freeze_calibration", "reset_calibration", "reset"):
            self.torque_off_cmd_at = t  # these flows switch torque themselves

    def gap(self, gap_ms: float) -> list[dict]:
        key = ("comm", 0)
        if gap_ms > self.rules.gap_ms:
            if key not in self.active:
                self.active.add(key)
                return [{"rule": "comm", "motor": None, "value": round(gap_ms, 1), "detail": "no station frame"}]
        else:
            self.active.discard(key)
        return []

    def feed(self, motors: list[dict], t: float) -> list[dict]:
        out = []

        def trip(rule, motor, value, bad, detail=""):
            key = (rule, motor)
            n = self.counts[key] = self.counts.get(key, 0) + 1 if bad else 0
            if n >= self.rules.samples:
                if key not in self.active:
                    self.active.add(key)
                    out.append({"rule": rule, "motor": motor, "value": value, "detail": detail})
            elif n == 0:
                self.active.discard(key)

        for m in motors:
            i = m["id"]
            if m.get("stamp_ns") and self.last_stamp.get(i) == m["stamp_ns"]:
                continue  # the same sample repeated in a newer bus frame: count each sample once
            self.last_stamp[i] = m.get("stamp_ns")
            trip("comm", i, m.get("err"), bool(m.get("err")), "station error on this motor")
            if "volt" not in m:
                continue
            trip("voltage", i, m["volt"], 0 < m["volt"] < self.rules.volt_min)
            trip("temperature", i, m["temp"], m["temp"] > self.rules.temp_max)
            trip("status", i, m["status"], m["status"] != 0, "status register 0x41")
            if m["torque"] == 1:
                self.torque_held[i] = True
                self.drop_at.pop(i, None)
            elif self.torque_held.get(i):
                # The command queue is polled every 100 ms, so the drop can show before its command: judge a drop only
                # after 1 s, and call it commanded when a torque-off command was seen within 1 s of the drop.
                t_drop = self.drop_at.setdefault(i, t)
                if self.torque_off_cmd_at >= t_drop - 1.0:
                    self.torque_held[i] = False
                    self.drop_at.pop(i, None)
            dropped = bool(self.torque_held.get(i)) and m["torque"] == 0 and t - self.drop_at.get(i, t) >= 1.0
            trip("torque_off", i, 0, dropped, "torque switched off without a torque-off command")
        return out


def follower_bus(frame: bytes, serial: str | None):
    for b in st3215_pb2.InferenceState.FromString(frame).buses:
        if serial is None and len(b.motors) == 8 or b.bus.serial_number == serial:
            return b
    return None


def hold(api: str, arm: str) -> dict:
    req = urllib.request.Request(f"{api}/arms/{arm}/hold", data=b"{}", method="POST", headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1.5) as r:
            return {"ok": True, "status": r.status}
    except Exception as e:  # report: the operator must cut power if the hold failed
        return {"ok": False, "error": str(e)}


async def run(a) -> int:
    out_path = Path(a.out) if a.out else REPO / "logs" / "motion" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_path, "a", buffering=1)

    def write(rec: dict) -> None:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    c = StationClient(a.station)
    await c.start()
    if not await c.wait_connected(5) or not await c.wait_frame(5):
        print(f"station not reachable at {a.station}", file=sys.stderr)
        return 2
    bus = follower_bus(c.latest_frame, a.bus)
    if bus is None:
        print("no 8-motor ElRobot bus on the station", file=sys.stderr)
        return 2
    serial = bus.bus.serial_number
    mapper = model = None
    try:  # joint angles from the frozen calibration (optional)
        from elrobot_ik.calibration.mapper import MotorMapper
        from elrobot_ik.kinematics.model import ElrobotModel
        from elrobot_ik.station.arms import find_arm, parse_frame
        model = ElrobotModel()
        mapper = MotorMapper(model.joint_limits)
    except Exception as e:
        print(f"(no joint angles: {e})", file=sys.stderr)
    write({"type": "meta", "t": time.time(), "v": 1, "bus": serial, "source": "telemetry_logger", "station": a.station,
           "ranges": {str(m.id): [m.range_min, m.range_max] for m in bus.motors},
           "offsets": {str(m.id): int.from_bytes(bytes(m.state)[0x1F:0x21], "little", signed=True) for m in bus.motors
                       if len(m.state) >= 0x21},
           "rules": vars(a.rules), "hold_on_stop": a.hold_on_stop, "note": a.note})
    wd = Watchdog(a.rules)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    seen_cmd: set[bytes] = set()
    try:
        seen_cmd.update(i for i, _ in await c.read_tail("commands", 64))
    except (StationError, asyncio.TimeoutError):
        pass
    last_stamp, last_frame_t, last_cmd_poll, last_hold = None, time.monotonic(), 0.0, -1e9
    t_end = time.monotonic() + a.seconds if a.seconds else None
    n_frames, gaps, vmin, tmax, trips = 0, [], {}, {}, []
    print(f"logging {serial} -> {out_path}" + ("  (HOLD on stop)" if a.hold_on_stop else "  (read-only)"), flush=True)
    while not stop.is_set() and (t_end is None or time.monotonic() < t_end):
        await asyncio.sleep(0.004)
        now_m, now = time.monotonic(), time.time()
        violations = []
        if not c.connected:
            write({"type": "comm", "t": now, "kind": "reconnect", "gap_ms": None, "motor": None, "detail": "station link down"})
        b = follower_bus(c.latest_frame, serial) if c.latest_frame else None
        if b is not None and b.monotonic_stamp_ns != last_stamp:
            gap = (now_m - last_frame_t) * 1000
            if last_stamp is not None:
                gaps.append(gap)
                if gap > 60:
                    write({"type": "comm", "t": now, "kind": "frame_gap", "gap_ms": round(gap, 1), "motor": None, "detail": ""})
            last_stamp, last_frame_t = b.monotonic_stamp_ns, now_m
            violations += wd.gap(0.0)  # a frame arrived: clears a latched comm-gap violation
            motors = [decode_motor(m) for m in sorted(b.motors, key=lambda m: m.id)]
            ids = {m["id"] for m in motors}
            for i in MOTORS:
                if i not in ids:
                    write({"type": "comm", "t": now, "kind": "motor_missing", "gap_ms": None, "motor": i, "detail": ""})
            q = None
            if mapper is not None:
                try:
                    snap = find_arm(parse_frame(c.latest_frame), serial)
                    if snap is not None and mapper.is_calibrated(snap):
                        q = [round(x, 5) for x in mapper.bus_angles(snap)]
                except Exception:
                    q = None
            write({"type": "servo", "t": now, "age_ms": round(c.frame_age_ms() or -1, 1), "m": motors, "q_rad": q})
            n_frames += 1
            for m in motors:
                if "volt" in m:
                    vmin[m["id"]] = min(vmin.get(m["id"], 99.0), m["volt"]) if m["volt"] > 0 else vmin.get(m["id"], 99.0)
                    tmax[m["id"]] = max(tmax.get(m["id"], 0), m["temp"])
            violations += wd.feed(motors, now)
        else:
            violations += wd.gap((now_m - last_frame_t) * 1000)
        if now_m - last_cmd_poll > 0.1:
            last_cmd_poll = now_m
            try:
                for i, data in await c.read_tail("commands", 16, timeout_s=1.0):
                    if i in seen_cmd:
                        continue
                    seen_cmd.add(i)
                    for rec in decode_commands(data):
                        wd.note_command(rec, now)
                        write({"type": "cmd", "t": now, **rec})
            except (StationError, asyncio.TimeoutError, ValueError):
                pass
        for v in violations:
            trips.append(v)
            ev = {"type": "event", "t": now, "kind": "stop", "id": None, "detail": v}
            print(f"STOP RULE {v['rule']} motor {v['motor']} value {v['value']} {v.get('detail', '')}", flush=True)
            if a.hold_on_stop and now_m - last_hold > 1.0:
                last_hold = now_m
                ev["detail"] = {**v, "hold": await asyncio.to_thread(hold, a.api, serial)}
                print(f"  HOLD -> {ev['detail']['hold']}", flush=True)
            write(ev)
    f.close()
    if model is not None:
        model.close()
    gaps.sort()
    p99 = gaps[int(0.99 * (len(gaps) - 1))] if gaps else 0
    print(f"frames {n_frames}, max gap {max(gaps) if gaps else 0:.0f} ms, p99 gap {p99:.0f} ms, "
          f"gaps > {a.rules.gap_ms:.0f} ms: {sum(g > a.rules.gap_ms for g in gaps)}")
    print("min V " + " ".join(f"m{i}:{vmin.get(i, 0):.1f}" for i in MOTORS) + "   max C " +
          " ".join(f"m{i}:{tmax.get(i, 0)}" for i in MOTORS))
    print(f"stop rules tripped: {len(trips)}  -> {out_path}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Ctrl-C)")
    p.add_argument("--hold-on-stop", action="store_true", help="POST hold to the arm API when a stop rule trips")
    p.add_argument("--note", default="")
    p.add_argument("--out", default="")
    p.add_argument("--bus", default=None, help="bus serial (default: the 8-motor bus)")
    p.add_argument("--station", default=os.environ.get("STATION_URL", "ws://127.0.0.1:8889/api"))
    p.add_argument("--api", default=os.environ.get("ARM_API", "http://127.0.0.1:8020/api/v1"))
    p.add_argument("--volt-min", type=float, default=Rules.volt_min)
    p.add_argument("--temp-max", type=int, default=Rules.temp_max)
    p.add_argument("--gap-ms", type=float, default=Rules.gap_ms)
    p.add_argument("--samples", type=int, default=Rules.samples, help="consecutive bad samples before a stop")
    a = p.parse_args()
    a.rules = Rules(volt_min=a.volt_min, temp_max=a.temp_max, gap_ms=a.gap_ms, samples=a.samples)
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
