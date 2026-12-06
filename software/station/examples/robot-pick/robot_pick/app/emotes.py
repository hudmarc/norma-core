"""Premade emotes on the SECOND ElRobot arm (the ex-leader, bus 5B61037142): nod, shake, celebrate (operator 2026-12-06:
"It should just do premade emotes, like nodding or shaking its head based on something that happens. Like if a berry
lands in the cup, it nods and does a celebration emote.").

    event(cfg, "in_cup")         # scene.py hooks: no-op unless config emotes.enabled; never raises, never blocks
    emote(["nod"], cfg)          # the same without the event table
    robot-pick emote nod         # dry run: reads the station, runs every check, prints the writes, sends nothing
    robot-pick emote nod --real  # moves the second arm (asks you to type 'go')

The arm is not calibrated, so no IK and no joint angles: every emote is a few small moves RELATIVE to where the
arm is, in raw servo steps, and ends back at the start. The station I/O runs in a subprocess with the elrobot-ik
API's Python (app/emote_runner.py: robot-pick's environment has no station client), detached, so a pick that
ends right after the event does not cut the nod short; one emote at a time (a lock file), later events are dropped.
The runner's checks (mirroring on either bus, the main arm's bus, 12 V, stale state, faults, the 15 deg / 300
steps/s caps, no wrap) are listed in its docstring; this module applies the same caps when it builds the spec.

Joint mapping (config emotes.joints): ASSUMED the standard ElRobot order. The station's bus state shows motor IDs
1-8 on this bus, and the station's mirroring drives leader ID n -> follower ID n, so as the leader of the pair its
ID n was the follower's joint n (1 base yaw, 4 elbow 2, 6 wrist pitch, 7 wrist roll). Where each servo sits on the
rebuilt arm, and which way is "down", is NOT verified: the first real nod tells (flip a sign, or change an id).

stdlib only at module level: scene.py imports this, and an ImportError here would stop the pick task.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # the robot-pick folder (config paths are relative to it)
RUNNER = HERE / "emote_runner.py"
STEPS_PER_DEG = 4096 / 360.0
MAX_DEG = 15.0
MAX_STEPS = 170
MAX_SPEED = 300

DEFAULTS: dict = {
    "enabled": False,                 # the event hooks; `robot-pick emote <name> --real` works without it
    "bus": "5B61037142",              # the second arm (ex-leader, 7.4 V ST3215s on ~7.5 V)
    "python": "../elrobot-ik-api/.venv/bin/python",   # has the station client + protobufs
    "speed": 200,                     # steps/s (hard cap 300)
    "accel": 10,                      # x100 steps/s^2
    "tol_steps": 15,                  # arrived
    "stall_tol_steps": 60,            # further than this when the time is up: stalled -> hold, latch
    "log": "data/emotes.log",
    "lock": "data/emote.lock",
    "latch": "data/emotes.latched",   # written after an abort: no emote until deleted
    "joints": {                       # name -> motor id on the second arm, sign (+1/-1) of a positive offset
        "base_yaw": {"id": 1, "sign": 1},      # J1
        "elbow2": {"id": 4, "sign": 1},        # J4
        "wrist_pitch": {"id": 6, "sign": 1},   # J6
        "wrist_roll": {"id": 7, "sign": 1},    # J7
    },
    "moves": {                        # keyframes in degrees relative to the start; the start is appended at the end
        "nod": [{"wrist_pitch": 10, "elbow2": 5}, {}, {"wrist_pitch": 10, "elbow2": 5}],
        "shake": [{"base_yaw": 10}, {"base_yaw": -10}, {"base_yaw": 10}, {"base_yaw": -10}],
        "celebrate": [{"wrist_roll": 12, "base_yaw": 5}, {"wrist_roll": -12, "base_yaw": -5},
                      {"wrist_roll": 12, "base_yaw": 5}, {"wrist_roll": -12, "base_yaw": -5}],
    },
    "events": {"in_cup": ["nod", "celebrate"], "missed": ["shake"], "cant_reach": ["shake"]},
}

_lock = threading.Lock()
_state: dict = {"proc": None, "latched": ""}


def settings(cfg: dict | None) -> dict:
    """DEFAULTS with config emotes: on top (joints / moves / events merged by name)."""
    s = copy.deepcopy(DEFAULTS)
    user = (cfg or {}).get("emotes") or {}
    if not isinstance(user, dict):
        raise ValueError("config emotes: must be a mapping")
    for k, v in user.items():
        if k in ("joints", "moves", "events") and isinstance(v, dict):
            s[k].update(v)
        else:
            s[k] = v
    return s


def _path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def build_spec(cfg: dict, names: list[str]) -> dict:
    """The runner's spec for these emotes, one after the other from one start. ValueError when anything is off."""
    s = settings(cfg)
    if isinstance(names, str):
        names = [names]
    if not names:
        raise ValueError("no emote named")
    speed, accel = int(s["speed"]), int(s["accel"])
    if not 1 <= speed <= MAX_SPEED:
        raise ValueError(f"emotes.speed {speed} outside 1..{MAX_SPEED} steps/s")
    if not 1 <= accel <= 50:
        raise ValueError(f"emotes.accel {accel} outside 1..50")
    main_bus = str((cfg.get("arm_api") or {}).get("arm_id", "5B8E113005"))
    bus = str(s["bus"])
    if not bus or bus == main_bus:
        raise ValueError(f"emotes.bus {bus!r} is the main arm: never")
    joints = s["joints"]
    frames: list[dict[int, int]] = []
    motors: set[int] = set()
    for n, name in enumerate(names):
        if name not in s["moves"]:
            raise ValueError(f"unknown emote {name!r} (config emotes.moves: {', '.join(s['moves'])})")
        if n > 0:
            frames.append({})  # back to the start between two emotes
        for frame in s["moves"][name]:
            out = {}
            for j, deg in (frame or {}).items():
                if j not in joints:
                    raise ValueError(f"emote {name}: joint {j!r} not in emotes.joints")
                deg = float(deg)
                if abs(deg) > MAX_DEG:
                    raise ValueError(f"emote {name}: {j} {deg:g} deg > {MAX_DEG:g} deg")
                mid, sign = int(joints[j]["id"]), int(joints[j].get("sign", 1))
                if sign not in (1, -1) or not 1 <= mid <= 8:
                    raise ValueError(f"emotes.joints.{j}: id 1..8 and sign +1/-1")
                steps = int(round(sign * deg * STEPS_PER_DEG))
                if abs(steps) > MAX_STEPS:
                    raise ValueError(f"emote {name}: {j} {steps} steps > {MAX_STEPS}")
                out[mid] = out.get(mid, 0) + steps
                motors.add(mid)
            frames.append(out)
    if not motors:
        raise ValueError(f"emotes {names} move no joint")
    station = (cfg.get("station") or {}).get("url", "ws://127.0.0.1:8889/api").replace("localhost", "127.0.0.1")
    return {"name": "+".join(names), "bus": bus, "main_bus": main_bus, "station_url": station,
            "motors": sorted(motors), "keyframes": frames, "speed": speed, "accel": accel,
            "tol_steps": int(s["tol_steps"]), "stall_tol_steps": int(s["stall_tol_steps"]),
            "lock_path": str(_path(s["lock"])), "latch_path": str(_path(s["latch"]))}


def command(cfg: dict, spec: dict, dry_run: bool = False) -> list[str]:
    py = _path(str(settings(cfg)["python"]))
    if not py.exists():
        raise FileNotFoundError(f"emotes.python {py} not found (the elrobot-ik API's venv: uv sync there)")
    return [str(py), "-I", "-u", str(RUNNER), "--spec", json.dumps(spec)] + (["--dry-run"] if dry_run else [])


def _env() -> dict:
    return {**os.environ, "OMP_NUM_THREADS": "2"}


def emote(names, cfg: dict | None = None) -> bool:
    """Start these emotes on the second arm in the background. False (and a printed reason) when not started.
    Never raises, never waits for the motion."""
    try:
        if cfg is None:
            from robot_pick import load_config

            cfg = load_config()
        s = settings(cfg)
        if not s.get("enabled"):
            return False
        if _state["latched"]:
            print(f"  emote skipped: latched off ({_state['latched']})")
            return False
        latch = _path(str(s["latch"]))
        if latch.exists():  # an earlier run aborted an emote (any process): the runner would refuse anyway
            print(f"  emote skipped: latched off after an abort; look at the second arm, then delete {latch}")
            return False
        with _lock:
            p = _state["proc"]
            if p is not None and p.poll() is None:
                print(f"  emote {names} skipped: one is running")
                return False
            spec = build_spec(cfg, names)
            log = _path(str(s["log"]))
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as f:
                f.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} emote {spec['name']}\n")
                f.flush()
                # detached: the pick may end (and this process exit) before the nod is done
                p = subprocess.Popen(command(cfg, spec), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     cwd=str(ROOT), env=_env(), start_new_session=True)
            _state["proc"] = p
        threading.Thread(target=_watch, args=(p, spec["name"], str(log)), daemon=True, name="emote").start()
        print(f"  emote: {spec['name']} on the second arm (log {log})")
        return True
    except Exception as e:  # noqa: BLE001 - an emote must never stop the pick task
        print(f"  emote {names} not started: {type(e).__name__}: {e}")
        return False


def _watch(p, name: str, log: str) -> None:
    try:
        rc = p.wait(timeout=120)
    except Exception:  # noqa: BLE001
        return
    if rc == 3:
        _state["latched"] = f"{name} aborted, see {log}"
        print(f"  emote {name} ABORTED (the second arm holds where it stopped): see {log}")
    elif rc not in (0, 4):
        print(f"  emote {name} not done (exit {rc}): see {log}")


def event(cfg: dict, name: str) -> bool:
    """A pick-task event (in_cup, missed, cant_reach) -> its emotes (config emotes.events). No-op unless
    emotes.enabled; never raises."""
    try:
        s = settings(cfg)
        if not s.get("enabled"):
            return False
        names = (s.get("events") or {}).get(name) or []
        return emote(list(names), cfg) if names else False
    except Exception as e:  # noqa: BLE001
        print(f"  emote for {name!r} not started: {type(e).__name__}: {e}")
        return False


# -- CLI: robot-pick emote <name...> [--real] ---------------------------------------------------------------------

def add_commands(sub) -> None:
    e = sub.add_parser("emote", help="SECOND arm (ex-leader): premade emote(s) nod | shake | celebrate (config "
                       "emotes.moves). Dry run (reads the station, prints the writes, sends nothing) unless --real")
    e.add_argument("name", nargs="+", help="one or more, run one after the other from one start")
    e.add_argument("--real", action="store_true", help="MOVE the second arm (asks you to type 'go')")


def cmd_emote(cfg: dict, args) -> int:
    try:
        spec = build_spec(cfg, args.name)
        cmd = command(cfg, spec, dry_run=not args.real)
    except (ValueError, FileNotFoundError, KeyError, TypeError) as e:
        print(f"emote: {e}")
        return 1
    s = settings(cfg)
    by_id = {int(v["id"]): k for k, v in s["joints"].items()}
    named = ", ".join(f"{m} ({by_id.get(m, '?')})" for m in spec["motors"])
    print(f"emote {spec['name']} on the SECOND arm, bus {spec['bus']} (never {spec['main_bus']}): "
          f"motors {named}, {spec['speed']} steps/s")
    for k, f in enumerate(spec["keyframes"]):
        print(f"  {k}: " + (", ".join(f"motor {m} {d:+d} steps ({d / STEPS_PER_DEG:+.1f} deg)" for m, d in f.items())
                            or "start"))
    print(f"  {len(spec['keyframes'])}: start")
    if args.real:
        print("\nThe second arm is NOT calibrated and its joint mapping is assumed (config emotes.joints).\n"
              "Its 7.4 V servos are weak. Watch it, keep a hand near its power. Mirroring on either arm is refused.")
        try:
            ok = input("type 'go' to move the SECOND arm: ").strip() == "go"
        except EOFError:
            ok = False
        if not ok:
            print("not moved")
            return 1
    else:
        print("\ndry run: reads the station, sends nothing (add --real to move)")
    print(end="", flush=True)  # the plan above the runner's lines
    return subprocess.call(cmd, cwd=str(ROOT), env=_env())


COMMANDS = {"emote": cmd_emote}
