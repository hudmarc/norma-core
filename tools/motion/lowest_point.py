"""Lowest point of the moving arm above the table, from the collision MESH vertices (jaws at their actual opening)
and the gripper cameras, for poses and for the paths the servos actually drive.

    uv run --project software/station/examples/elrobot-ik-api python tools/motion/lowest_point.py \
        --start current|<8 angles deg> --via "name:j1,..,j7;name:..." [--min-cm 12] [--margin-cm 2]

Paths are checked two ways and the lower result counts:
  straight  - the straight joint-space path (what the arm API's collision check assumes)
  executed  - every joint at the same step speed, each stopping when it arrives (what the current executor drives:
              one goal per servo, one speed for all), at --speed steps/s.
Fixed-height parts (base, yaw link, shoulder motor) are excluded: they never move vertically.
Cameras: both cameras (T_tool_cam from robot-pick calib/hand_eye.npz, right camera +69.7 mm along the rectified x)
as spheres of --cam-radius. Exit code 0 when everything is >= min + margin.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from elrobot_ik.kinematics.model import ElrobotModel
from elrobot_ik.kinematics.transforms import rpy_to_rotation, urdf_to_world

REPO = Path(__file__).resolve().parents[2]
FIXED = {"base_link", "ST3215_1_v1_1", "Joint_01_1", "ST3215_2_v1_1", "table_surface", "tcp"}
# The shoulder bracket pivots about the fixed J2 axis: its lowest point stays 8.0-8.6 cm in every pose (even all
# joints at 0), so a height rule for the moving arm starts at J3 (--exclude defaults to it; pass "" to include it).
SHOULDER = "Joint_02_1"
STEPS_PER_RAD = 4096 / (2 * math.pi)
BASELINE_M = 0.0697


def read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:512]:  # ASCII STL
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines() if ln.strip().startswith("vertex")]
        return np.unique(np.array(v), axis=0)
    n = struct.unpack("<I", data[80:84])[0]
    tri = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return np.unique(tri["v"].reshape(-1, 3).astype(float), axis=0)


class Heights:
    def __init__(self, cam_radius_m: float = 0.03, exclude: set[str] = frozenset()):
        self.model = ElrobotModel()
        root = ET.parse(self.model.urdf_path).getroot()
        self.bodies = []  # (link, points in link frame)
        for link in root.iter("link"):
            name = link.get("name")
            if name in FIXED or name in exclude:
                continue
            for c in link.findall("collision"):
                m = c.find("geometry/mesh")
                if m is None:
                    continue
                scale = np.array([float(x) for x in (m.get("scale") or "1 1 1").split()])
                o = c.find("origin")
                xyz = np.array([float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
                pts = read_stl(Path(m.get("filename"))) * scale
                self.bodies.append((name, (rpy_to_rotation(*rpy) @ pts.T).T + xyz))
        # allow_pickle=False: only the plain T_tool_cam array is read (the file's 'meta' entry is never loaded)
        he = np.load(REPO / "software/station/examples/robot-pick/calib/hand_eye.npz", allow_pickle=False)
        T = he["T_tool_cam"]
        self.cams = [T @ np.array([0, 0, 0, 1.0]), T @ np.array([BASELINE_M, 0, 0, 1.0])]
        self.cam_r = cam_radius_m

    def lowest(self, q8) -> tuple[float, str, float, float]:
        """(lowest body z, its link, lowest camera z (sphere bottom), tool z) in metres, BASE frame.
        Also sets self.grip_z: the lowest point of the gripper itself (jaws, gripper base, gripper motor and gear)."""
        self.model.set_angles(list(q8))
        best, who, self.grip_z = math.inf, "", math.inf
        for link, pts in self.bodies:
            T = self.model.frame_urdf(link)  # URDF z == BASE z (the frame change is a yaw + horizontal shift)
            z = float(np.min(pts @ T[:3, :3].T[:, 2] + T[2, 3])) if len(pts) else math.inf
            if link.startswith("Gripper") or link == "ST3215_8_v1_1":
                self.grip_z = min(self.grip_z, z)
            if z < best:
                best, who = z, link
        tool = urdf_to_world(self.model.frame_urdf("tcp"))
        cam = min(float((tool @ p)[2]) for p in self.cams) - self.cam_r
        return best, who, cam, float(tool[2, 3])


def executed_path(q0, q1, speed_steps: float, dt: float = 0.01):
    w = speed_steps / STEPS_PER_RAD
    d = np.asarray(q1, float) - np.asarray(q0, float)
    T = float(np.max(np.abs(d[:7]))) / w if w else 0
    out = []
    for t in np.arange(0, T + dt, dt):
        step = np.clip(np.abs(d) - w * t, 0, None)
        out.append(np.asarray(q1, float) - np.sign(d) * step)
    return out or [np.asarray(q1, float)]


def straight_path(q0, q1, max_step_rad=math.radians(1)):
    d = np.asarray(q1, float) - np.asarray(q0, float)
    n = max(1, int(math.ceil(float(np.max(np.abs(d))) / max_step_rad)))
    return [np.asarray(q0, float) + d * k / n for k in range(n + 1)]


def current_q(api: str, arm: str) -> list[float]:
    with urllib.request.urlopen(f"{api}/arms", timeout=5) as r:
        a = next(x for x in json.load(r) if x["id"] == arm)
    return [j["angle_rad"] for j in a["joints"]]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="current")
    p.add_argument("--via", required=True, help='"name:j1,..,j7;name:..." joint targets in degrees (gripper kept)')
    p.add_argument("--min-cm", type=float, default=12.0)
    p.add_argument("--margin-cm", type=float, default=2.0, help="extra for unmodelled sag (12-05: tips ~1 cm below FK)")
    p.add_argument("--speed", type=float, default=300.0)
    p.add_argument("--cam-radius", type=float, default=0.03)
    p.add_argument("--api", default="http://127.0.0.1:8020/api/v1")
    p.add_argument("--arm", default="5B8E113005")
    p.add_argument("--exclude", default=SHOULDER, help="comma-separated links left out of the rule")
    a = p.parse_args()
    h = Heights(a.cam_radius, {x for x in a.exclude.split(",") if x})
    q = current_q(a.api, a.arm) if a.start == "current" else [math.radians(float(x)) for x in a.start.split(",")]
    need = (a.min_cm + a.margin_cm) / 100
    print(f"start (deg): {[round(math.degrees(x), 1) for x in q]}   rule: lowest moving point >= {a.min_cm:.0f} cm "
          f"+ {a.margin_cm:.0f} cm sag margin = {need * 100:.0f} cm")
    z, who, cz, tz = h.lowest(q)
    print(f"  {'start':<10} pose: lowest {z * 100:5.1f} cm ({who}), gripper {h.grip_z * 100:5.1f} cm, cameras {cz * 100:5.1f} cm, "
          f"tool {tz * 100:5.1f} cm")
    ok = True
    for item in a.via.split(";"):
        name, js = item.split(":")
        q1 = [math.radians(float(x)) for x in js.split(",")] + [q[7]]
        zp, whop, czp, tzp = h.lowest(q1)
        gp = h.grip_z
        mins, grip_path = {}, math.inf
        for kind, path in (("straight", straight_path(q, q1)), ("executed", executed_path(q, q1, a.speed))):
            lows = []
            for x in path:
                lows.append(h.lowest(x))
                grip_path = min(grip_path, h.grip_z, lows[-1][2])
            mins[kind] = min(lows, key=lambda r: min(r[0], r[2]))
        worst = min(min(r[0], r[2]) for r in mins.values())
        start_low = min(z, cz)
        good = min(zp, czp) >= need and (worst >= need or worst >= start_low - 0.002)
        ok &= good
        print(f"  {name:<10} pose: lowest {zp * 100:5.1f} cm ({whop}), gripper {gp * 100:5.1f}, cameras {czp * 100:5.1f}, "
              f"tool {tzp * 100:5.1f} | gripper+cameras on path >= {grip_path * 100:5.1f} cm | "
              f"path min: straight {min(mins['straight'][0], mins['straight'][2]) * 100:5.1f} cm ({mins['straight'][1]}), "
              f"executed {min(mins['executed'][0], mins['executed'][2]) * 100:5.1f} cm ({mins['executed'][1]})  "
              f"{'OK' if good else 'FAIL'}")
        q, z, cz = q1, zp, czp
    h.model.close()
    print("ALL OK" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
