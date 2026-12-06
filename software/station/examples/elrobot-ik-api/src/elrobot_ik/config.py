"""Service settings, read from environment variables."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

SPEED_RANGE = (100, 1500)
ACCEL_RANGE = (5, 100)


def clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class Settings:
    station_url: str = "ws://localhost:8889/api"
    host: str = "0.0.0.0"
    port: int = 8010
    motion_speed: int = 600
    motion_accel: int = 30
    stale_after_ms: int = 500
    arrival_tolerance_steps: int = 15
    final_tolerance_steps: int = 30  # after the nudges, a residual this small still counts as reached (sag)
    motion_timeout_s: float = 8.0  # per attempt: give up waiting if the arm is still moving after this
    settle_min_s: float = 0.35  # never 'settled' sooner than this after the goal (a slow start is not a stop)
    sync_joints: bool = False  # scale speed/accel per joint to arrive together (2026-12-06: looked wobbly, loaded J2 more: off)
    sync_min_speed: int = 20  # steps/s floor for the smallest joint moves
    settle_window_s: float = 0.15  # positions unchanged this long = stopped (2026-12-06: 0.4 -> 0.15, operator: no pauses)
    settle_jitter_steps: int = 2
    max_nudges: int = 2  # re-command by the residual this many times when servos stop short
    # Short by more than this = blocked (the jaws on the table, an object in the way), not load sag
    # (measured 25-29 steps): never pushed further, and its goal is pulled back to where it stopped.
    # Pushing a blocked servo on keeps it at full torque until its overload protection cuts the
    # output, and the joint (or the whole arm, if the supply sags) goes limp.
    max_nudge_steps: int = 100  # 2026-12-06: J4 sags 66 steps out of the folded rest (load 9.6 %): not a block
    # The gripper closes on things by design. Its torque is capped while it moves (0..1000), and once
    # the jaws stop on an object its goal is set this many steps past where they stopped, so it keeps
    # a bounded squeeze instead of driving at the closed end stop until its overload protection trips.
    gripper_torque_limit: int = 500
    gripper_squeeze_steps: int = 60

    # -- synchronized execution (motion_profile) ---------------------------------------------------------
    # The lead motor gets the request's speed/accel (clamped to SPEED_RANGE / ACCEL_RANGE); the others get
    # proportionally less, down to this floor in steps/s (never 0: 0 = unlimited on the servo).
    min_sync_speed: int = 1
    blend_min_speed: int = 20  # POST /goals: no joint slower than this (steps/s), so a short leftover never crawls
    poll_s: float = 0.02  # executor poll period; the station samples each servo at 50 Hz
    # Power: one ~4 A, 12 V adapter feeds all 8 servos; its current limit shows as voltage sag. Low
    # accelerations keep the peak current down. max_accel caps every move's (lead) Acc register below
    # ACCEL_RANGE's 100; heavy_accel_budget > 0 additionally lowers a move's acceleration until the Acc
    # registers of heavy_joints (J2-J4) sum to at most this many LSB (the path stays synchronized).
    max_accel: int = 30
    heavy_joints: tuple[int, ...] = (2, 3, 4)
    heavy_accel_budget: int = 0  # 0 = off; to be set from a current measurement on the arm

    # -- execution monitor (motion_monitor): stop rules while a move runs; a stop holds the arm ------------
    comms_timeout_ms: float = 100.0  # no new frame / no new sample of a motor for this long (rest: max gap 28 ms)
    max_failed_reads: int = 3  # consecutive failed reads of one motor (the lead's 3-distinct-sample debounce)
    debounce_samples: int = 3  # every other rule must hold on this many consecutive distinct samples (60 ms)
    min_voltage_v: float = 10.2  # any servo below this: stop (and refuse to start)
    max_temperature_c: int = 60
    track_error_deg: float = 5.0  # arm joint this far from its synchronized profile ...
    track_error_s: float = 0.2
    torque_readback_s: float = 0.08  # after a torque-on: wait for fresh samples (50 Hz/motor) before reading it back
    mirroring_release_s: float = 1.5  # after a needed stop-mirror: wait this long for the station's torque-off  # ... for longer than this: blocked / collision
    track_lag_allow_s: float = 0.1  # the profile is compared over [t - this, t]: command and frame latency
    readback_grace_s: float = 0.3  # goal/speed registers must read back as written this long after the write
    readback_tolerance_steps: int = 1

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        return cls(
            station_url=env.get("STATION_URL", cls.station_url),
            host=env.get("IK_HOST", cls.host),
            port=int(env.get("IK_PORT", cls.port)),
            motion_speed=int(env.get("MOTION_SPEED", cls.motion_speed)),  # clamped where used
            motion_accel=int(env.get("MOTION_ACCEL", cls.motion_accel)),
            stale_after_ms=int(env.get("STALE_AFTER_MS", cls.stale_after_ms)),
            comms_timeout_ms=float(env.get("MOTION_COMMS_TIMEOUT_MS", cls.comms_timeout_ms)),
            track_error_deg=float(env.get("MOTION_TRACK_ERROR_DEG", cls.track_error_deg)),
            min_voltage_v=float(env.get("MOTION_MIN_VOLTAGE_V", cls.min_voltage_v)),
            max_accel=int(env.get("MOTION_MAX_ACCEL", cls.max_accel)),
            heavy_accel_budget=int(env.get("MOTION_HEAVY_ACCEL_BUDGET", cls.heavy_accel_budget)),
        )
