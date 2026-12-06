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
    motion_timeout_s: float = 8.0  # per attempt: give up waiting if the arm is still moving after this
    settle_window_s: float = 0.4  # positions unchanged this long = the servos have stopped
    settle_jitter_steps: int = 2
    max_nudges: int = 2  # re-command by the residual this many times when servos stop short
    # Short by more than this = blocked (the jaws on the table, an object in the way), not load sag
    # (measured 25-29 steps): never pushed further, and its goal is pulled back to where it stopped.
    # Pushing a blocked servo on keeps it at full torque until its overload protection cuts the
    # output, and the joint (or the whole arm, if the supply sags) goes limp.
    max_nudge_steps: int = 60
    # The gripper closes on things by design. Its torque is capped while it moves (0..1000), and once
    # the jaws stop on an object its goal is set this many steps past where they stopped, so it keeps
    # a bounded squeeze instead of driving at the closed end stop until its overload protection trips.
    gripper_torque_limit: int = 500
    gripper_squeeze_steps: int = 60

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
        )
