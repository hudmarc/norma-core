"""Language-driven zero-shot pick with the NormaCore ElRobot. See PLAN.md and docs/STATUS.md."""
import copy
import json
import os
import urllib.request
from pathlib import Path

# OpenCV's OpenCL path on this Mac only produces cache errors; must be set before cv2 is imported.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"

# Robot profiles (config.yaml `robots:`): each robot has its own arm (bus serial), cameras and calibration
# files (stereo pair, camera-on-gripper, self mask, object memory). The active one's calibration folder:
_ACTIVE = {"calib_dir": ROOT / "calib", "robot": None}


def calib_path(name: str) -> Path:
    """A file or folder in the active robot's calibration folder (config robots.<name>.calib_dir)."""
    return _ACTIVE["calib_dir"] / name


def robot_data_path(name: str) -> Path:
    """A file in the active robot's own data folder, data/<robot>/ (its object memory)."""
    return ROOT / "data" / (_ACTIVE["robot"] or "default") / name


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def apply_robot(cfg: dict, name: str) -> dict:
    """cfg with robot profile `name` applied: its arm_id, calib_dir, and any section it overrides (cameras,
    safety...). Makes its calibration folder the active one. cfg["robot"] is then the profile's name."""
    robots = cfg.get("robots") or {}
    if name not in robots:
        raise ValueError(f"no robot {name!r} in config.yaml robots: {sorted(robots)}")
    prof = dict(robots[name])
    arm_id, calib_dir = prof.pop("arm_id"), prof.pop("calib_dir", f"calib/{name}")
    prof.pop("description", None)
    out = _merge(cfg, prof)
    out["arm_api"] = {**out["arm_api"], "arm_id": str(arm_id)}
    out["robot"], out["calib_dir"] = name, str((ROOT / calib_dir).resolve())
    _ACTIVE["calib_dir"], _ACTIVE["robot"] = Path(out["calib_dir"]), name
    return out


def connected_arms(cfg: dict, timeout: float = 2.0) -> list[dict] | None:
    """The arms the arm API sees right now (GET /arms), or None when it does not answer."""
    url = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1").rstrip("/") + "/arms"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def detect_robot(cfg: dict, arms: list[dict] | None = None) -> tuple[str, str]:
    """(profile name, why) for `robot: auto`: the profile whose arm is on the station; else the first one."""
    robots = list((cfg.get("robots") or {}).items())
    arms = connected_arms(cfg) if arms is None else arms
    first = robots[0][0]
    if arms is None:
        return first, f"arm API not answering: using {first}"
    ids = {a["id"] for a in arms}
    here = [n for n, p in robots if str(p["arm_id"]) in ids]
    if len(here) == 1:
        return here[0], f"arm {cfg['robots'][here[0]]['arm_id']} is connected"
    if len(here) > 1:
        return here[0], f"arms of {', '.join(here)} are all connected: using {here[0]} (pick another on the page or with --robot)"
    return first, f"no profile's arm is connected (station sees {sorted(ids) or 'none'}): using {first}"


def load_config(path: Path = CONFIG_PATH, robot: str | None = None) -> dict:
    """The config with a robot profile applied: `robot`, else config.yaml's `robot:` value. "auto" uses the
    first profile here (no network); `select_robot` picks the connected one."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not cfg.get("robots"):
        return cfg
    cfg["robot_setting"] = cfg.get("robot", "auto")
    name = robot or cfg["robot_setting"]
    return apply_robot(cfg, next(iter(cfg["robots"])) if name == "auto" else name)


def select_robot(robot: str | None = None, path: Path = CONFIG_PATH) -> tuple[dict, str]:
    """(config, why) for commands and `serve`: --robot, else config.yaml's `robot:`; "auto" asks the arm
    API which profile's arm is connected."""
    cfg = load_config(path)
    name = robot or cfg.get("robot_setting", "auto")
    if name == "auto":
        name, why = detect_robot(cfg)
    else:
        why = "--robot" if robot else "config.yaml robot:"
    return load_config(path, robot=name), why
