"""The work area: a sphere the tool point must stay inside, set in the Station's station.yaml.

    work-area:
      radius-m: 0.40
      center-m: [0.0, 0.0, 0.0]   # optional; BASE frame (base yaw axis at table level, X fwd, Y left, Z up)

The file is config.yaml `station.config`, else `station.data_dir`/station.yaml. No file, or no
`work-area` in it, means no sphere (the workspace box still applies). A bad value raises: a typo must
not silently switch the limit off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from robot_pick import ROOT


@dataclass(frozen=True)
class WorkArea:
    radius_m: float
    center_m: tuple[float, float, float]
    source: str  # the station.yaml it came from

    def distance(self, p) -> float:
        """Distance (m) of a BASE-frame point from the centre."""
        return float(np.linalg.norm(np.asarray(p, float)[:3] - np.asarray(self.center_m)))

    def contains(self, p, tol: float = 1e-6) -> bool:
        return self.distance(p) <= self.radius_m + tol

    def to_json(self) -> dict:
        return {"shape": "sphere", "radius_m": self.radius_m, "center_m": list(self.center_m),
                "frame": "BASE", "units": "m", "source": self.source}


def station_yaml_path(cfg: dict) -> Path:
    st = cfg.get("station", {}) or {}
    if st.get("config"):
        return (ROOT / st["config"]).resolve()
    return (ROOT / st.get("data_dir", "../../bin/station") / "station.yaml").resolve()


def load_work_area(cfg: dict) -> WorkArea | None:
    path = station_yaml_path(cfg)
    if not path.is_file():
        return None
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    wa = doc.get("work-area")
    if wa is None:
        return None
    if not isinstance(wa, dict) or set(wa) - {"radius-m", "center-m"}:
        raise ValueError(f"{path}: work-area takes radius-m and center-m only, got {wa!r}")
    r = wa.get("radius-m")
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0:
        raise ValueError(f"{path}: work-area.radius-m must be a positive number of metres, got {r!r}")
    c = wa.get("center-m", [0.0, 0.0, 0.0])
    if not (isinstance(c, list) and len(c) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                         and math.isfinite(v) for v in c)):
        raise ValueError(f"{path}: work-area.center-m must be [x, y, z] in metres, got {c!r}")
    return WorkArea(float(r), tuple(float(v) for v in c), str(path))
