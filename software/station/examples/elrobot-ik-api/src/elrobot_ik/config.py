"""Service settings, read from environment variables."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

SPEED_RANGE = (100, 1500)
ACCEL_RANGE = (1, 100)  # units of 100 steps/s^2; low = long, gentle ramps


def clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class Settings:
    station_url: str = "ws://localhost:8889/api"
    host: str = "0.0.0.0"
    port: int = 8010
    motion_speed: int = 400  # steps/s of the motor with the longest way (the others are scaled to arrive with it)
    motion_accel: int = 8  # x 100 steps/s^2: ~0.5 s to reach full speed, and as long to stop
    stale_after_ms: int = 500
    arrival_tolerance_steps: int = 15
    motion_timeout_s: float = 8.0  # per attempt, at least: a long slow move gets 1.5x its own duration + 2 s
    settle_window_s: float = 0.4  # positions unchanged this long = the servos have stopped
    settle_jitter_steps: int = 2
    max_nudges: int = 2  # re-command by the residual this many times when servos stop short
    # Short by more than this = blocked (the jaws on the table, an object in the way), not load sag
    # (measured 25-29 steps): never pushed further, and its goal is pulled back to where it stopped.
    # Pushing a blocked servo on keeps it at full torque until its overload protection cuts the
    # output, and the joint (or the whole arm, if the supply sags) goes limp.
    # Measured on a 12 V arm. Sag scales with how weak the servos are, so a lower-voltage arm (a 7.4 V
    # one sags ~1.6x as far) gets this times 12 V / its supply, at most twice (nudge_limit_steps).
    max_nudge_steps: int = 60
    # The gripper closes on things by design. Its torque is capped while it moves (0..1000), and once
    # the jaws stop on an object its goal is set this many steps past where they stopped, so it keeps
    # a bounded squeeze instead of driving at the closed end stop until its overload protection trips.
    gripper_torque_limit: int = 500
    gripper_squeeze_steps: int = 60
    # Arm motors' torque limit for every move (0..1000 = 0..100 %, RAM). The Station leaves 500 after a
    # calibration Save: half strength, too little for a 7.4 V shoulder to lift the stretched-out arm, which
    # stopped ~19 deg short and was reported "stalled". The servos' overload protection still applies
    # (load over 50 % for 2.54 s drops the output to 20 %).
    arm_torque_limit: int = 1000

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
            arm_torque_limit=max(0, min(1000, int(env.get("ARM_TORQUE_LIMIT", cls.arm_torque_limit)))),
        )
