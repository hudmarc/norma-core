"""Lowest point of the robot's bodies above the table (z = 0, BASE frame) from the URDF collision meshes.

The tool point (tcp) is one point; the jaws, the gripper housing and the wrist servos extend centimetres beyond it
and beyond every link origin. This module transforms the vertices of every moving link's collision mesh with the
placo model's link poses (elrobot_ik) and reports the lowest one. Not modelled: anything not in the URDF (the wrist
camera and its cable).

Bodies whose height is fixed by design are skipped (the base, the yaw link and the shoulder servos), as in
robot-pick's SafeArm._path_clearance: they sit on or near the table in every pose.
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

FIXED_HEIGHT = ("base_link", "table_surface", "Joint_01_1", "ST3215_1_v1_1", "ST3215_2_v1_1")


def load_stl(path: str | Path) -> np.ndarray:
    """Unique vertices (N, 3) of a binary or ASCII STL, in file units."""
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * n and n > 0:
        rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        tri = np.frombuffer(data, dtype=rec, count=n, offset=84)
        verts = tri["v"].reshape(-1, 3).astype(float)
    else:
        text = data.decode("ascii", errors="replace").split()
        verts = np.array([[float(text[k + 1]), float(text[k + 2]), float(text[k + 3])]
                          for k, w in enumerate(text) if w == "vertex"], float)
    return np.unique(verts, axis=0)


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


class BodyModel:
    """Collision-mesh points per moving link, in each link's frame; `lowest(q)` -> (z_m, link)."""

    def __init__(self, model=None, skip=FIXED_HEIGHT):
        from elrobot_ik.kinematics.model import ElrobotModel
        from elrobot_ik.kinematics.transforms import urdf_to_world

        self.model = model or ElrobotModel()
        self._to_world = urdf_to_world
        root = ET.parse(self.model.urdf_path).getroot()
        base = Path(self.model.urdf_path).parent
        self.points: dict[str, np.ndarray] = {}
        for link in root.findall("link"):
            name = link.get("name")
            if name in skip:
                continue
            chunks = []
            for col in link.findall("collision"):
                mesh = col.find("geometry/mesh")
                if mesh is None:
                    continue
                fn = Path(mesh.get("filename", ""))
                fn = fn if fn.is_absolute() else base / fn
                scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
                o = col.find("origin")
                xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
                v = load_stl(fn) * scale
                chunks.append(v @ _rpy(*rpy).T + xyz)
            if chunks:
                self.points[name] = np.vstack(chunks)

    def heights(self, q) -> dict[str, float]:
        """Lowest z (m, BASE frame) of each moving link's collision mesh at joint angles q (8)."""
        self.model.set_angles(list(map(float, q)))
        out = {}
        for name, p in self.points.items():
            T = self._to_world(self.model.frame_urdf(name))
            out[name] = float((p @ T[2, :3] + T[2, 3]).min())
        return out

    def lowest(self, q) -> tuple[float, str]:
        h = self.heights(q)
        name = min(h, key=h.get)
        return h[name], name
