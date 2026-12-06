"""Top-down grasp from an observed object: jaw turn, opening, grasp height, and "is it holding?".

The jaws close along the tool's X axis (URDF: Gripper_Jaw_01/02 slide +-25.5 mm along tool X). With
the gripper pointing down (rpy(-pi/2, 0, yaw)), tool X in BASE is (cos yaw, sin yaw, 0): the jaws
close along the direction `yaw`. To grip across an object's narrow side, yaw = long axis + 90 deg.
The gripper is symmetric, so yaw and yaw + 180 deg are the same grasp: take the one nearest the
current yaw (least wrist turn). Roundish footprints keep the current yaw.

Heights are FK tool-point heights (tool point = closed jaws' tip edge; with the gripper vertical the
open jaw tips sit 0-1 mm above it, so the jaws need no extra allowance). The real tips sit LOWER than
FK: 8.8-10.8 mm at 11-17 cm reach (measured 2026-12-05, link flex + gear play), so the 1.2 cm floor
puts the real tips ~0.2 cm (+-0.4) above the table and a 3 cm object's 1.5 cm grasp ~0.5 cm above it.
Config grasp.sag_m (default SAG_M = 0: FK only, the old behaviour) makes `min_tip_z_m` a floor for the
REAL tips (FK floor = min_tip_z_m + sag_m) and refuses an object the real tips cannot grip at least
grasp.min_grip_m (default 4 mm) below its top while staying on that floor, instead of closing above it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

SAG_M = 0.0  # FK tool point minus the real jaw tips (m); measured ~0.010 (2026-12-05): set grasp.sag_m
MIN_GRIP_M = 0.004  # with sag_m set: the real tips must reach at least this far below the object's top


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
    sag = g.get("sag_m", SAG_M)
    z_grasp = max(g["min_tip_z_m"] + sag, top - depth)  # with sag_m: a floor for the REAL tips (see top)
    # Open at least min_open_frac: a too-narrow opening lands the jaw tips on the object and drives it
    # into the table (a close look once measured a 3.5 cm strawberry as 2 mm wide).
    open_frac = min(1.0, max(g.get("min_open_frac", 0.0), (across + g["open_margin_m"]) / max_open))
    ok, reason = True, ""
    if across + 0.004 > max_open:
        ok, reason = False, f"{across * 100:.1f} cm across is wider than the jaws open ({max_open * 100:.0f} cm)"
    elif top - table < 0.006:
        ok, reason = False, f"only {(top - table) * 100:.1f} cm tall: nothing to grip"
    elif sag > 0 and top - (z_grasp - sag) < g.get("min_grip_m", MIN_GRIP_M):
        ok, reason = False, (f"top {top * 100:.1f} cm: the real jaw tips (~{sag * 1000:.0f} mm under the planned "
                             f"{z_grasp * 100:.1f} cm) must stay {g['min_tip_z_m'] * 100:.1f} cm above the table, "
                             f"so they would close {max(0.0, top - (z_grasp - sag)) * 1000:.0f} mm below its top")
    z_hover = max(top + g["hover_m"], g.get("min_hover_z_m", 0.0))
    return GraspPlan(float(obj.centroid[0]), float(obj.centroid[1]), yaw, z_hover, z_grasp,
                     open_frac, across, ok, reason)


def combine_looks(first, close, *, min_points_frac: float = 0.3, min_size_frac: float = 0.5):
    """The object to grasp from the first look (view pose) and the close look (straight above it).

    The close look is only trusted for WHERE the object is (xy, footprint turn). Straight above at
    ~5 cm the stereo depth can be badly wrong: it once put a 3.5 x 2.5 cm strawberry's top at -0.9 cm
    (below the table) from 391 pixels, sized 2 x 1 mm, and the grasp hovered and opened for that.
    So: a close look with far fewer 3D points than the first, or a footprint under half the first's,
    is ignored; otherwise its xy is kept, but the top, height and footprint are never smaller than the
    first look's (too high costs a shallower grasp; too low drives the jaws into the object).
    Returns (object, note)."""
    if close is None:
        return first, "not seen again from above: first estimate kept"
    l1, w1 = max(first.size[0], 1e-6), max(first.size[1], 1e-6)
    size_frac = min(close.size[0] / l1, close.size[1] / w1)
    if close.n_points < min_points_frac * first.n_points or size_frac < min_size_frac:
        return first, (f"close look unreliable ({close.n_points} vs {first.n_points} points, footprint "
                       f"{size_frac * 100:.0f} % of the first): first estimate kept")
    top = max(first.top_z, close.top_z)
    table = first.table_z
    size = (max(first.size[0], close.size[0]), max(first.size[1], close.size[1]), top - table)
    return replace(close, top_z=top, size=size, table_z=table), "close look: position updated"



def holding(gripper_frac: float, cfg: dict) -> tuple[bool, float]:
    """(is something between the jaws, opening in mm) after closing on it: closed fully = missed."""
    mm = gripper_frac * cfg["max_open_mm"]
    return mm >= cfg["holding_min_mm"], mm
