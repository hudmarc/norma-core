"""Forward kinematics of the ElRobot from its URDF, in plain numpy, in the BASE (= arm API world) frame.

Uses the arm API's "model" URDF (GET /urdf?variant=model), which adds the `tcp` frame (tool point:
centre of the closed jaws' tip edge) and a table frame. IK, collision checks and motion stay in the
arm API (placo); this is for the Rerun twin, safety checks and camera poses (eye-in-hand).
"""
from __future__ import annotations

import math
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MOTOR_JOINTS = [f"rev_motor_0{i}" for i in range(1, 9)]
ARM_JOINTS = MOTOR_JOINTS[:7]
MIMIC = {"rev_motor_08_1": -0.0115, "rev_motor_08_2": 0.0115}  # jaw slide per gripper-gear radian
OFF_PART_M = 0.10  # a link frame this far from the link's centre of mass is a CAD origin, not on the part
BASE_YAW_AXIS_URDF_Y = 0.042489  # the arm API's world origin sits on the base yaw axis


def rot_rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def rpy_of(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of rot_rpy (same convention as the arm API)."""
    sp = max(-1.0, min(1.0, -R[2, 0]))
    if abs(sp) < 1 - 1e-9:
        return math.atan2(R[2, 1], R[2, 2]), math.asin(sp), math.atan2(R[1, 0], R[0, 0])
    return 0.0, math.asin(sp), math.atan2(-R[0, 1], R[1, 1])


def make_T(R: np.ndarray, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def axis_angle(axis: np.ndarray, a: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


_R_WU = rot_rpy(0, 0, -math.pi / 2)
T_WORLD_URDF = make_T(_R_WU, _R_WU @ np.array([0.0, -BASE_YAW_AXIS_URDF_Y, 0.0]))


def _origin(el) -> np.ndarray:
    o = el.find("origin") if el is not None else None
    xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    return make_T(rot_rpy(*rpy), xyz)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    T_origin: np.ndarray
    axis: np.ndarray
    lower: float = -math.inf
    upper: float = math.inf


@dataclass
class Visual:
    link: str
    mesh: str  # file name, served by the arm API under /urdf/assets/
    T_origin: np.ndarray
    scale: tuple = (1.0, 1.0, 1.0)


@dataclass
class RobotModel:
    joints: dict[str, Joint]
    root: str
    visuals: list[Visual] = field(default_factory=list)
    coms: dict[str, np.ndarray] = field(default_factory=dict)  # link -> centre of mass in the link frame (m)

    @classmethod
    def from_xml(cls, xml: str) -> "RobotModel":
        r = ET.fromstring(xml)
        joints = {}
        for j in r.findall("joint"):
            lim = j.find("limit")
            ax = j.find("axis")
            joints[j.get("name")] = Joint(
                j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                _origin(j), np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()]),
                float(lim.get("lower")) if lim is not None and lim.get("lower") else -math.inf,
                float(lim.get("upper")) if lim is not None and lim.get("upper") else math.inf)
        children = {j.child for j in joints.values()}
        root = next(link.get("name") for link in r.findall("link") if link.get("name") not in children)
        visuals, coms = [], {}
        for link in r.findall("link"):
            com = link.find("inertial/origin")
            if com is not None and com.get("xyz"):
                coms[link.get("name")] = np.array([float(v) for v in com.get("xyz").split()])
            for v in link.findall("visual"):
                m = v.find("geometry/mesh")
                if m is not None:
                    sc = tuple(float(s) for s in m.get("scale", "1 1 1").split())
                    visuals.append(Visual(link.get("name"), m.get("filename").split("/")[-1], _origin(v), sc))
        return cls(joints, root, visuals, coms)

    @classmethod
    def from_api(cls, base_url: str = "http://127.0.0.1:8020") -> "RobotModel":
        with urllib.request.urlopen(f"{base_url}/urdf?variant=model", timeout=5) as f:
            return cls.from_xml(f.read().decode())

    @classmethod
    def from_file(cls, path: Path) -> "RobotModel":
        return cls.from_xml(Path(path).read_text())

    def limits(self, names=ARM_JOINTS) -> np.ndarray:
        """(N, 2) lower/upper joint limits in radians."""
        return np.array([[self.joints[n].lower, self.joints[n].upper] for n in names])

    def fk_all(self, q8) -> dict[str, np.ndarray]:
        """World (BASE) pose of every link for the 8 motor angles (arm joints 1-7 + gripper gear)."""
        q = dict(zip(MOTOR_JOINTS, map(float, q8)))
        q.update({n: r * q.get("rev_motor_08", 0.0) for n, r in MIMIC.items()})
        poses = {self.root: T_WORLD_URDF.copy()}
        pending = list(self.joints.values())
        while pending:
            rest = []
            for j in pending:
                if j.parent not in poses:
                    rest.append(j)
                    continue
                M = np.eye(4)
                a = q.get(j.name, 0.0)
                if j.type in ("revolute", "continuous"):
                    M[:3, :3] = axis_angle(j.axis, a)
                elif j.type == "prismatic":
                    M[:3, 3] = j.axis / np.linalg.norm(j.axis) * a
                poses[j.child] = poses[j.parent] @ j.T_origin @ M
            if len(rest) == len(pending):
                raise ValueError(f"disconnected joints: {[j.name for j in rest]}")
            pending = rest
        return poses

    def body_points(self, q8) -> dict[str, np.ndarray]:
        """A point on each link (BASE, m): its frame origin, or its centre of mass where the frame lies off
        the part. The jaws' frames are their CAD origins, ~40 cm away: the frame would put a jaw under
        the table (or high above it) while the real jaw is at the gripper."""
        out = {}
        for link, T in self.fk_all(q8).items():
            c = self.coms.get(link)
            out[link] = T[:3, :3] @ c + T[:3, 3] if c is not None and np.linalg.norm(c) > OFF_PART_M else T[:3, 3]
        return out

    def tcp(self, q8) -> np.ndarray:
        return self.fk_all(q8)["tcp"]
