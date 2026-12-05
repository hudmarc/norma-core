"""Top-down grasp from an observed object: jaw turn, opening, grasp height, and "is it holding?".

The jaws close along the tool's X axis (URDF: Gripper_Jaw_01/02 slide +-25.5 mm along tool X). With
the gripper pointing down (rpy(-pi/2, 0, yaw)), tool X in BASE is (cos yaw, sin yaw, 0): the jaws
close along the direction `yaw`. To grip across an object's narrow side, yaw = long axis + 90 deg.
The gripper is symmetric, so yaw and yaw + 180 deg are the same grasp: take the one nearest the
current yaw (least wrist turn). Roundish footprints keep the current yaw.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class GraspPlan:
    x: float
    y: float
    yaw: float  # rad, jaw closing direction in BASE
    z_hover: float  # tool point above the object's top
    z_grasp: float  # tool point (jaw tips) for closing
    open_frac: float  # gripper opening before descending, 0..1
    width_m: float  # object width across the jaws
    ok: bool
    reason: str = ""

    def describe(self) -> str:
        return (f"grasp at ({self.x * 100:.1f}, {self.y * 100:.1f}) cm, jaws turned {math.degrees(self.yaw):.0f} deg, "
                f"open {self.open_frac:.2f}, hover {self.z_hover * 100:.1f} cm, close at {self.z_grasp * 100:.1f} cm "
                f"(object {self.width_m * 100:.1f} cm across the jaws)" + ("" if self.ok else f"  NOT GRASPABLE: {self.reason}"))


def nearest_equivalent(yaw: float, ref: float) -> float:
    """yaw + k*pi closest to ref."""
    return ref + math.remainder(yaw - ref, math.pi)


def grasp_yaw(long_axis: float, length: float, width: float, ref_yaw: float, round_ratio: float = 1.25) -> float:
    if width <= 0 or length / width < round_ratio:
        return ref_yaw
    return nearest_equivalent(long_axis + math.pi / 2, ref_yaw)


def plan_grasp(obj, ref_yaw: float, cfg: dict) -> GraspPlan:
    """obj: ObjectObs (centroid, top_z, size, yaw, table_z). cfg: config 'grasp' section."""
    g = cfg
    length, width, height = obj.size
    yaw = grasp_yaw(obj.yaw, length, width, ref_yaw)
    across = width if yaw != ref_yaw or length / max(width, 1e-6) >= 1.25 else max(length, width)
    max_open = g["max_open_mm"] / 1000
    top = obj.top_z
    table = max(obj.table_z, 0.0)
    depth = min(g["depth_m"], 0.5 * max(top - table, 0.0))
    z_grasp = max(g["min_tip_z_m"], top - depth)
    open_frac = min(1.0, (across + g["open_margin_m"]) / max_open)
    ok, reason = True, ""
    if across + 0.004 > max_open:
        ok, reason = False, f"{across * 100:.1f} cm across is wider than the jaws open ({max_open * 100:.0f} cm)"
    elif top - table < 0.006:
        ok, reason = False, f"only {(top - table) * 100:.1f} cm tall: nothing to grip"
    return GraspPlan(float(obj.centroid[0]), float(obj.centroid[1]), yaw, top + g["hover_m"], z_grasp,
                     open_frac, across, ok, reason)


def holding(gripper_frac: float, cfg: dict) -> tuple[bool, float]:
    """(is something between the jaws, opening in mm) after closing on it: closed fully = missed."""
    mm = gripper_frac * cfg["max_open_mm"]
    return mm >= cfg["holding_min_mm"], mm
