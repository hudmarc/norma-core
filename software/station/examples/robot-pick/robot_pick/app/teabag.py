"""Tea bag into the cup by its green tab (operator 2026-12-06):

  "The robot should pick up using the green tab. Under 2mm jaw width, we can use 70% load. The tea bag should be
  lifted up, held for 2 seconds in place to reduce swinging, and then put in the cup while the tab is put outside:
  the tea bag vertical, lowered centred; after a couple of centimetres, before letting the tab go, the jaws move
  outside the rim."

  robot-pick teabag [--into cup] [--real] [--rerun] [--cup-xy X,Y]

Sequence (every arm move is checked in the twin before anything moves, as joint targets the real arm then runs):
  1. find   one look: "tea bag" + "green tab"/"green label" (Grounding DINO) and an HSV green mask in/near the
            bag's box; the tab's pixels go through the rays onto the table plane (the tab is too thin for depth):
            centre and narrow side in BASE. The cup: known size (into.known_containers.cup), rim-circle centre.
  2. grip   gripper-down (tilted outward when out of reach), jaws ~20 mm open across the tab's narrow side, the tips
            down to teabag.tip_z_m (model; the arm sags ~1-1.4 cm, so the real tips are at the tab), close to the
            closed floor at teabag.grip_load_pct, then AT ONCE the same goal at teabag.hold_load_pct (ST3215
            overload protection: > ~25 % output for ~2 s limits the servo and sets status 0x20, which the
            telemetry watchdog turns into a HOLD).
  3. lift   straight up (upright posture table, same reach and bearing, small steps) until the hanging bag is
            clear of the rim height, then hold still teabag.hold_s so it stops swinging.
  4. place  over the cup centre at that height, settle, lower slowly (centred) until the bag's bottom is
            teabag.into_m inside the rim (the jaws stay above it), swing J1 so the tab is teabag.out_past_rim_m
            outside the cup wall (the string drapes over the rim), lower a little, open, up, back to look.

Twin checks per move (joint path samples): SafeArm (limits, table, meshes, work area), the arm's meshes vs the cup
(a cylinder: radius + teabag.cup_margin_m, up to the rim + margin) and the other objects' boxes, and the hanging bag
(a vertical segment hang_m under the tab, teabag.bag_radius_m thick): while its bottom is below the rim + margin it
must be inside the cup opening or wholly outside the cup, never across the wall; above the table once lifted.
"""
from __future__ import annotations

import contextlib
import io
import math
import time
from dataclasses import dataclass, field

import numpy as np

from robot_pick.app import viz_demo as vd  # Rerun demo panel/plots: every call is a no-op without --rerun

DEFAULTS = {
    "prompts": ["tea bag", "green tab", "green label"],
    "bag_words": ["tea bag", "teabag", "bag"],
    "tab_words": ["tab", "label", "tag"],
    "tab_colour": "green",
    "tab_search_px": 80,          # look for the green tab this far around the tea bag's box (left image, px)
    "tab_min_px": 30,             # fewest green pixels that make a tab
    "tab_max_box_px": 160,        # no tab or bag box: any box this small that is >= 30 % green is taken for the tab
    "tab_z_m": 0.002,             # the tab lies flat on the table: its centre this high
    "open_mm": 20.0,              # jaws this far apart over the tab (wider if its narrow side needs it)
    "open_margin_mm": 6.0,
    "tip_z_m": 0.016,             # MODEL jaw-tip height when closing on the tab (the arm sags ~1-1.4 cm here: the
                                  # real tips end ~0-3 mm up; 0.013-0.015 touched the table: tune this first)
    "hover_z_m": 0.045,
    "travel_z_m": [0.075, 0.065, 0.055],
    "tilts_deg": [0, 15, 25, 35],  # gripper-down first, then leaned outward (scene._pose)
    "close_frac": 0.0,            # close to the closed floor (the jaws meet at ~0.06: the tab stops them earlier)
    "grip_load_pct": 70,          # operator: under 2 mm jaw width 70 % is allowed
    "hold_load_pct": 20,          # re-commanded at once: below the ~25 % overload threshold
    "api_max_load_pct": 50,       # the arm API refuses more (elrobot-ik api/schemas.py GripperRequest: le=50)
    "holding_min_mm": 1.0,        # gap reading above this after the close = holding (weak: closed-empty reads 3-4.4)
    "hang_m": 0.07,               # tab to the bag's bottom when hanging (the larger of this and the detection's)
    "max_hang_m": 0.12,
    "sag_m": 0.01,                # the real tab hangs this much lower than the model's tool point
    "lift_clear_m": 0.02,         # the hanging bag this far above the rim while carried
    "hold_s": 2.0,                # still, once lifted (the swinging dies down)
    "settle_s": 1.0,              # still, over the cup, before lowering
    "into_m": 0.02,               # lower until the bag's bottom is this far inside the rim
    "jaw_rim_clear_m": 0.02,      # the jaw tips never lower than the rim + this while over the cup
    "out_past_rim_m": 0.015,      # then the tab this far outside the cup wall
    "lower_outside_m": 0.03,      # and down this much before opening (the tab rests outside)
    "release_open_frac": 0.4,
    "bag_radius_m": 0.02,         # the hanging bag, seen from above (a 5 x 6 cm bag hangs ~4 cm wide)
    "bag_margin_m": 0.003,
    "cup_margin_m": 0.008,        # the arm's meshes keep out of the cup's cylinder + this
    "max_tilt_deg": 60,           # jaws over the cup (a hanging bag does not roll off tilted jaws)
    "step_m": 0.02,               # posture steps of the straight lift / carry / lowering
    "tol_m": 0.006,               # posture table match: reach and height within this
    "speed_fraction": 0.15,       # lift and carry (a swinging bag: slow)
    "lower_speed_fraction": 0.10,
}


def tcfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("teabag") or {})}


@dataclass
class Tab:
    xy: np.ndarray            # (2,) BASE, m
    z: float
    yaw: float                # long axis about +Z (rad, mod pi)
    length: float             # m
    width: float              # m (the narrow side: the jaws close across it)
    n_px: int = 0
    source: str = ""

    def describe(self) -> str:
        return (f"tab at ({self.xy[0] * 100:.1f}, {self.xy[1] * 100:.1f}) cm, {self.length * 100:.1f} x "
                f"{self.width * 100:.1f} cm, long axis {math.degrees(self.yaw):.0f} deg ({self.n_px} px, {self.source})")


@dataclass
class Cup:
    centroid: np.ndarray      # (3,)
    top_z: float
    radius: float
    label: str = "cup"
    size: tuple = ()
    yaw: float = 0.0

    def __post_init__(self):
        self.size = (2 * self.radius, 2 * self.radius, self.top_z)


@dataclass
class Step:
    name: str
    kind: str                 # move | gripper | grip | pause | release | look
    qs: list = field(default_factory=list)   # move: joint targets (7,) in order (one blended motion)
    value: float = 0.0        # gripper: opening; pause: seconds
    fraction: float | None = None


# -- tab localisation -----------------------------------------------------------------------------------------------

def _rays_to_plane(u, v, K, T_bc, z: float, cam: str = "L", baseline_m: float = 0.0):
    """Pixels (u, v) of the rectified left (or right) image -> points on the plane z (BASE), (N, 3); rows that do
    not meet it in front of the camera are NaN."""
    R = T_bc[:3, :3]
    o = T_bc[:3, 3] + (R @ np.array([baseline_m, 0.0, 0.0]) if cam == "R" else 0.0)
    pix = np.vstack([np.asarray(u, float), np.asarray(v, float), np.ones(len(u))])
    rays = R @ (np.linalg.inv(K) @ pix)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - o[2]) / rays[2]
    P = (o[:, None] + t * rays).T
    P[~(t > 0)] = np.nan
    return P


def tab_from_mask(mask: np.ndarray, K: np.ndarray, T_bc: np.ndarray, *, z: float = 0.002, cam: str = "L",
                  baseline_m: float = 0.0, min_px: int = 30, source: str = "mask") -> Tab | None:
    """The tab from its pixel mask: every pixel through its ray onto the table plane at z (the tab is flat and too
    thin for the depth map), then the footprint's centre and principal axes in metres (2-98 % extents)."""
    v, u = np.nonzero(mask)
    if len(u) < min_px:
        return None
    P = _rays_to_plane(u, v, K, T_bc, z, cam, baseline_m)  # OpenCV: pixel (u, v)'s centre is at (u, v)
    xy = P[np.isfinite(P[:, 0]), :2]
    if len(xy) < min_px:
        return None
    c = xy.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((xy - c).T))
    major, minor = V[:, 1], V[:, 0]
    a, b = (xy - c) @ major, (xy - c) @ minor
    length = float(np.percentile(a, 98) - np.percentile(a, 2))
    width = float(np.percentile(b, 98) - np.percentile(b, 2))
    c = c + major * (np.percentile(a, 98) + np.percentile(a, 2)) / 2 + minor * (np.percentile(b, 98) + np.percentile(b, 2)) / 2
    yaw = math.atan2(major[1], major[0])
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2  # mod pi, in [-90, 90) deg
    return Tab(np.asarray(c, float), z, yaw, length, width, int(len(xy)), source)


def _has(text: str, words) -> bool:
    t = (text or "").lower()
    return any(w in t for w in words)


def tab_mask(img_bgr: np.ndarray, boxes_tab: list, boxes_bag: list, t: dict) -> tuple[np.ndarray, str]:
    """Green pixels in the tab detections' boxes (+10 px), else around the tea bag's boxes (+tab_search_px); the
    largest blob. A tab box without green pixels (another colour, or too dark) is used as the mask itself."""
    import cv2

    from robot_pick.perception.detect.colour import colour_mask

    H, W = img_bgr.shape[:2]
    region = np.zeros((H, W), np.uint8)

    def add(boxes, pad):
        for x0, y0, x1, y1 in boxes:
            region[max(0, int(y0 - pad)):min(H, int(y1 + pad) + 1), max(0, int(x0 - pad)):min(W, int(x1 + pad) + 1)] = 1

    add(boxes_tab, 10)
    src = "tab box"
    if not region.any():
        add(boxes_bag, t["tab_search_px"])
        src = "around the bag"
    if not region.any():
        return region, "nothing to search"
    m = colour_mask(img_bgr, t["tab_colour"]) & (region * 255)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[k, cv2.CC_STAT_AREA] >= t["tab_min_px"]:
            return (lab == k).astype(np.uint8), f"{t['tab_colour']} pixels, {src}"
    if boxes_tab:  # no colour: the detector's best tab box itself
        out = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = boxes_tab[0]
        out[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = 1
        return out, "tab box (no colour)"
    return np.zeros((H, W), np.uint8), f"no {t['tab_colour']} pixels {src}"


def find_tab(cfg: dict, r: dict, baseline_m: float = 0.0):
    """(Tab or None, bag footprint corners (4, 2) or None, note) from one observation (Scene.observe's dict)."""
    t = tcfg(cfg)
    dets = [(cam, d) for cam, d, _ in r.get("detections", []) if cam == "L"]
    text = lambda d: f"{d.phrase or ''} {d.label}"  # noqa: E731
    tabs = sorted([d for _, d in dets if _has(text(d), t["tab_words"])], key=lambda d: -d.score)
    bags = sorted([d for _, d in dets if _has(text(d), t["bag_words"]) and not _has(text(d), t["tab_words"])],
                  key=lambda d: -d.score)
    if not tabs and not bags:  # nms keeps one box per place: the tag may be under another name ('blueberry', 'toy')
        from robot_pick.perception.detect.colour import colour_mask

        green = colour_mask(r["image"], t["tab_colour"]) > 0

        def frac(d):
            x0, y0, x1, y1 = (int(v) for v in d.box)
            patch = green[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
            return float(patch.mean()) if patch.size else 0.0

        tabs = sorted([d for _, d in dets if max(d.box[2] - d.box[0], d.box[3] - d.box[1]) <= t["tab_max_box_px"]
                       and frac(d) >= 0.3], key=lambda d: -frac(d))
    mask, how = tab_mask(r["image"], [d.box for d in tabs], [d.box for d in bags], t)
    tab = tab_from_mask(mask, r["K"], r["T_base_cam"], z=t["tab_z_m"], min_px=t["tab_min_px"], source=how)
    bag = None
    if bags:
        x0, y0, x1, y1 = bags[0].box
        P = _rays_to_plane([x0, x1, x1, x0], [y0, y0, y1, y1], r["K"], r["T_base_cam"], 0.003)
        bag = P[:, :2] if np.all(np.isfinite(P)) else None
    return tab, bag, how


def hang_from(t: dict, tab: Tab, bag_corners) -> tuple[float, str]:
    """How far the bag hangs below the tab: the larger of teabag.hang_m and the farthest bag corner from the tab on
    the table (string + bag, if the string lies stretched), at most teabag.max_hang_m."""
    h = float(t["hang_m"])
    if bag_corners is None:
        return h, f"{h * 100:.1f} cm (config)"
    far = float(np.max(np.linalg.norm(np.asarray(bag_corners) - tab.xy, axis=1)))
    if far > t["max_hang_m"]:
        return float(t["max_hang_m"]), (f"{t['max_hang_m'] * 100:.1f} cm (the bag lies {far * 100:.1f} cm from the tab: "
                                         "capped; it may still touch the rim)")
    return max(h, far), f"{max(h, far) * 100:.1f} cm ({'detection' if far > h else 'config'})"


# -- the grip -------------------------------------------------------------------------------------------------------

def grip_tab(safe, cfg: dict) -> dict:
    """Close on the tab to the closed floor at the grip cap, then at once the same goal at the hold cap (no prompt:
    it only lowers the force) whenever the close went out (also if the call raised). Not after a close that was
    never sent (cancelled, stopped, a fault before moving) or that the operator HELD: that HOLD stands.
    Returns {ok, status, gap_mm, holding, caps}."""
    t, g = tcfg(cfg), cfg["grasp"]
    want = float(t["grip_load_pct"])
    grip = min(want, float(t["api_max_load_pct"]))
    hold = min(float(t["hold_load_pct"]), grip)
    if grip < want:
        print(f"  NOTE: grip cap {want:.0f} % asked, the arm API accepts at most {t['api_max_load_pct']:.0f} %: "
              f"closing at {grip:.0f} % (raise elrobot-ik GripperRequest.max_load_pct le=50 and restart it for more)")
    goal = float(t["close_frac"])

    def hold_now() -> dict:
        auto = getattr(safe, "auto", False)
        safe.auto = True  # the hold re-command must follow at once: no 'go' prompt in between
        vd.grip(cap=hold)
        try:
            return safe.gripper(goal, max_load_pct=hold)
        finally:
            safe.auto = auto

    vd.grip(cap=grip)
    try:
        first = safe.gripper(goal, max_load_pct=grip)
    except BaseException:
        hold_now()  # the close may have gone out: never leave it at the grip cap
        raise
    if "motion" not in first or first.get("status") == "held":
        print(f"  tab grip: close not done ({first.get('status')} {first.get('problems', '')}): no hold re-command")
        return {"ok": False, "status": first.get("status"), "gap_mm": math.nan, "holding": False, "caps": (grip, hold),
                "first": first, "second": None}
    second = hold_now()
    gap = safe.arm.state().gripper * g["max_open_mm"]
    holding = gap >= t["holding_min_mm"]
    print(f"  tab grip: closed at {grip:.0f} % ({first.get('status')}), holding at {hold:.0f} % ({second.get('status')}); "
          f"jaws read {gap:.1f} mm -> {'holding (gap check only: closed-empty reads 3-4.4 mm)' if holding else 'EMPTY'}")
    ok = bool(first.get("ok") and second.get("ok"))
    return {"ok": ok, "status": second.get("status") if first.get("ok") else first.get("status"), "gap_mm": gap,
            "holding": holding, "caps": (grip, hold), "first": first, "second": second}


# -- planning in the twin -------------------------------------------------------------------------------------------

def cup_keepout(cup, margin: float) -> tuple:
    """The cup as a solid cylinder for scene._hits (kind 'wall' with r_in = 0)."""
    return ("wall", float(cup.centroid[0]), float(cup.centroid[1]), 0.0, cup.radius + margin, cup.top_z + margin, "cup")


def _boxes(cfg: dict, others) -> list:
    m = cfg.get("into", {}).get("keepout_margin_m", 0.008)
    out = []
    for o in others or []:
        if isinstance(o, tuple):  # already a keep-out (scene._keepouts' ("box", ...))
            out.append(o)
            continue
        out.append(("box", float(o.centroid[0]), float(o.centroid[1]), float(getattr(o, "yaw", 0.0) or 0.0),
                    o.size[0] / 2 + m, o.size[1] / 2 + m, o.top_z + m, o.label))
    return out


def bag_problem(p_tab: np.ndarray, hang: float, cup, others_boxes: list, t: dict, *, table: bool = True) -> str:
    """The hanging bag (a vertical segment hang under the tab, bag_radius thick) at one tool point: '' if clear."""
    zb = float(p_tab[2]) - hang - t["sag_m"]
    br, m = t["bag_radius_m"], t["bag_margin_m"]
    if table and zb < 0.0:
        return f"the bag would drag on the table (bottom {zb * 100:.1f} cm)"
    if cup is not None and zb < cup.top_z + m:
        d = math.hypot(p_tab[0] - cup.centroid[0], p_tab[1] - cup.centroid[1])
        if cup.radius - br - m < d < cup.radius + br + m:
            return f"the bag would hit the cup rim (bottom {zb * 100:.1f} cm, {d * 100:.1f} cm from its centre)"
    for k in others_boxes:
        _, cx, cy, yaw, hl, hw, top, name = k
        dx, dy = p_tab[0] - cx, p_tab[1] - cy
        a, b = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        if abs(a) < hl + br and abs(b) < hw + br and zb < top:
            return f"the bag would hit the {name}"
    return ""


class Planner:
    """Moves checked one after another in the twin (sim = a SafeArm over SimArm or the offline twin)."""

    def __init__(self, cfg: dict, sim, cup, others=(), hang: float | None = None):
        from robot_pick.app import scene

        self.cfg, self.t, self.sim, self.cup = cfg, tcfg(cfg), sim, cup
        self.hang = float(self.t["hang_m"] if hang is None else hang)
        self.boxes = _boxes(cfg, others)
        self.keep = self.boxes + ([cup_keepout(cup, self.t["cup_margin_m"])] if cup is not None else [])
        self.table = scene._posture_table(sim)
        self.scene = scene

    # one checked move
    def check_move(self, q7, label: str, *, bag: str = "off") -> str:
        """Move the twin to q7; '' if SafeArm passes it and no path sample hits a keep-out (bag: 'off' = not
        hanging yet / anymore, 'hang' = hanging under the tab, 'hang_low' = hanging, may be below the table check)."""
        sc = self.scene
        q0 = self.sim.arm.q.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            r = self.sim.move_to_joints(np.asarray(q7, float)[:7], label=label)
        if not r.get("ok"):
            return f"{label}: {'; '.join(r.get('problems', [])) or r.get('status')}"
        qs = sc._path(q0, self.sim.arm.q.copy())
        if hit := sc._hits(self.sim, qs, self.keep):
            return f"{label}: {hit}"
        if bag != "off":
            for q in qs:
                p = self.sim.model.tcp(q)[:3, 3]
                if why := bag_problem(p, self.hang, self.cup, self.boxes, self.t, table=bag == "hang"):
                    return f"{label}: {why}"
        return ""

    def check_pose(self, T, label: str) -> tuple:
        """IK move to a tool pose in the twin: (q7 reached, '') or (None, problem)."""
        sc = self.scene
        q0 = self.sim.arm.q.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            r = self.sim.move_to(T, label=label)
        if not r.get("ok"):
            return None, f"{label}: {'; '.join(r.get('problems', [])) or r.get('status')}"
        if hit := sc._hits(self.sim, sc._path(q0, self.sim.arm.q.copy()), self.keep):
            return None, f"{label}: {hit}"
        return self.sim.arm.q[:7].copy(), ""

    # posture table
    def postures(self, x: float, y: float, z: float, q_prev, *, max_tilt: float | None = None, below: bool = False) -> list:
        """Upright postures with the tool point at (x, y, z) within tol_m (below: z - tol_m .. z), J7 kept, nearest to
        q_prev first."""
        tb, tol = self.table, self.t["tol_m"]
        mt = self.t["max_tilt_deg"] if max_tilt is None else max_tilt
        rr, b = math.hypot(x, y), math.atan2(y, x)
        dz = tb["z"] - z
        sel = (np.abs(tb["r"] - rr) <= tol) & (dz >= -tol) & (dz <= (0.0 if below else tol)) & (tb["tilt"] <= mt)
        if not sel.any():
            return []
        Q = np.array(tb["q"][sel], float)
        Q[:, 0] = b - tb["off"][sel]
        Q[:, 6] = q_prev[6]
        lim = self.sim.model.limits()[:7]
        mrg = math.radians(5)
        ok = np.all((Q >= lim[:, 0] + mrg) & (Q <= lim[:, 1] - mrg), axis=1)
        Q = Q[ok]
        d = np.abs(Q[:, :6] - np.asarray(q_prev)[:6]).max(axis=1)  # the biggest joint change
        return [Q[i] for i in np.argsort(d)]

    def line(self, pts: list, label: str, *, bag: str, tries: int = 6, last_below: bool = False) -> tuple:
        """Through tool points in posture-table steps, each the nearest posture that passes. (qs, '')/(None, why)."""
        qs = []
        for k, (x, y, z) in enumerate(pts):
            q_prev = self.sim.arm.q.copy()
            why = f"{label} {k + 1}/{len(pts)}: no upright posture reaches ({x * 100:.1f}, {y * 100:.1f}, {z * 100:.1f}) cm"
            for q in self.postures(x, y, z, q_prev, below=last_below and k == len(pts) - 1)[:tries]:
                self.sim.arm.q = q_prev.copy()
                bad = self.check_move(q, f"{label} {k + 1}/{len(pts)}", bag=bag)
                if not bad:
                    qs.append(self.sim.arm.q[:7].copy())
                    why = ""
                    break
                why = bad
            if why:
                self.sim.arm.q = q_prev
                return None, why
        return qs, ""

    def max_height_over(self, x: float, y: float) -> float:
        tb, tol = self.table, self.t["tol_m"]
        sel = (np.abs(tb["r"] - math.hypot(x, y)) <= tol) & (tb["tilt"] <= self.t["max_tilt_deg"])
        return float(tb["z"][sel].max()) if sel.any() else 0.0


def _steps_between(p0, p1, step: float) -> list:
    n = max(1, int(math.ceil(np.linalg.norm(np.asarray(p1) - np.asarray(p0)) / step)))
    return [tuple(np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * k / n) for k in range(1, n + 1)]


def plan_grasp_tab(pl: Planner, tab: Tab) -> dict:
    """Above -> hover -> tips at tip_z, jaws across the narrow side; gripper-down first, then tilted outward (the
    tilt's lowest jaw point kept at tip_z: a flat tab needs the tips at the table)."""
    from robot_pick.app import scene
    from robot_pick.planning.grasp import nearest_equivalent

    t, cfg = pl.t, pl.cfg
    x, y = float(tab.xy[0]), float(tab.xy[1])
    mid = scene._yaw(cfg)
    yaw0 = nearest_equivalent(tab.yaw + math.pi / 2, mid)  # the jaws close across the narrow side
    yaws = [yaw0, yaw0 + math.pi, yaw0 - math.pi]
    q_start = pl.sim.arm.q.copy()
    tried = []
    saved = (scene.PICK_CONTEXT.get("tilt", 0.0), scene.PICK_CONTEXT.get("tilt_dz", 0.0))
    try:
        for tilt in t["tilts_deg"]:
            scene.PICK_CONTEXT["tilt"] = float(tilt)
            for yw in yaws:
                dz = 0.0
                if tilt:
                    pl.sim.arm.q = q_start.copy()
                    with contextlib.redirect_stdout(io.StringIO()):
                        r = pl.sim.move_to(scene._pose(x, y, t["tip_z_m"], yw), label="tilted grasp")
                    if not r.get("ok") and "outside" not in str(r.get("problems", "")):
                        tried.append(f"tilt {tilt}, jaws {math.degrees(yw):.0f}: unreachable")
                        continue
                    tc = pl.sim.tool_clearance
                    if tc is not None:
                        h = tc.heights(np.asarray(pl.sim.arm.q, float))
                        low = min((v for k, v in h.items() if "Jaw" in k), default=t["tip_z_m"])
                        dz = max(0.0, t["tip_z_m"] - low)
                for z_t in t["travel_z_m"]:
                    pl.sim.arm.q = q_start.copy()
                    out, bad = [], ""
                    for label, z in (("above the tab", z_t + dz), ("hover", t["hover_z_m"] + dz), ("down to the tab", t["tip_z_m"] + dz)):
                        q, bad = pl.check_pose(scene._pose(x, y, z, yw), label)
                        if q is None:
                            break
                        out.append((label, q))
                    if not bad:
                        return {"ok": True, "moves": out, "tilt": float(tilt), "dz": dz, "yaw": yw, "travel": z_t}
                    tried.append(f"tilt {tilt}, jaws {math.degrees(yw):.0f}, travel {z_t * 100:.1f}: {bad}")
    finally:
        scene.PICK_CONTEXT["tilt"], scene.PICK_CONTEXT["tilt_dz"] = saved
    pl.sim.arm.q = q_start
    return {"ok": False, "problem": "no checked way down to the tab: " + " | ".join(tried[-6:])}


def plan_place(pl: Planner, tab_xy, z_grip: float) -> dict:
    """From the grip (twin at the grasp joints): straight up, carry over the cup, lower centred, swing out past the
    rim, lower, (open), up, look. Returns {ok, steps: [(name, kind, qs)], info} or {ok: False, problem}."""
    from robot_pick.app import scene

    t, cup, hang = pl.t, pl.cup, pl.hang
    x, y = float(tab_xy[0]), float(tab_xy[1])
    cx, cy = float(cup.centroid[0]), float(cup.centroid[1])
    z_carry = cup.top_z + t["lift_clear_m"] + hang + t["sag_m"]
    # carrying needs the longest the bag may hang (hang: config or detection, the larger); lowering it in needs the
    # shortest, or a bag that hangs less than the detection's far corner suggests stays above the rim
    z_in = max(cup.top_z - t["into_m"] + min(hang, t["hang_m"]), cup.top_z + t["jaw_rim_clear_m"] + t["sag_m"])
    top_cup = pl.max_height_over(cx, cy)
    info = {"z_carry": z_carry, "z_in": z_in, "hang": hang,
            "max_hang": top_cup - cup.top_z - t["lift_clear_m"] - t["sag_m"]}
    if top_cup < z_carry:
        return {"ok": False, "info": info, "problem": (
            f"the tab must be {z_carry * 100:.1f} cm up to carry a bag hanging {hang * 100:.1f} cm over the "
            f"{cup.top_z * 100:.1f} cm rim; over the cup the arm reaches {top_cup * 100:.1f} cm (tilt <= "
            f"{t['max_tilt_deg']:.0f} deg): at most {info['max_hang'] * 100:.1f} cm of hang")}
    steps = []
    # 1. straight up at the tab (the bag leaves the table on the way: no bag check until it hangs free), to the carry
    #    height, or as high as the arm reaches there (at least the bag clear of the table by lift_clear_m)
    z_free = hang + t["sag_m"] + 0.005
    z_hold = min(z_carry, pl.max_height_over(x, y) - t["tol_m"])
    if z_hold < hang + t["sag_m"] + t["lift_clear_m"]:
        return {"ok": False, "info": info, "problem": (
            f"the arm cannot lift the tab {(hang + t['sag_m'] + t['lift_clear_m']) * 100:.1f} cm up where it lies "
            f"({math.hypot(x, y) * 100:.1f} cm out): a bag hanging {hang * 100:.1f} cm would not leave the table")}
    ups = [(x, y, z) for z in np.arange(z_grip + t["step_m"], z_hold - 1e-3, t["step_m"])] + [(x, y, z_hold)]
    k = next((i for i, p in enumerate(ups) if p[2] >= z_free), len(ups) - 1)
    lo, hi = ups[:k + 1], ups[k + 1:]  # the bag is checked from the first waypoint where it hangs free
    qs, why = pl.line(lo, "straight up", bag="off")
    if qs is None:
        return {"ok": False, "info": info, "problem": why}
    qs2, why = pl.line(hi, "straight up", bag="hang")
    if qs2 is None:
        return {"ok": False, "info": info, "problem": why}
    # one move to the top (2026-12-06: the 10 small blended steps stalled 4 runs in a row on the real arm, the berries'
    # one-move lift never did); the twin checked the stepped line, the direct joint move stays close to it
    steps.append(("straight up", "move", [(qs + qs2)[-1]], t["speed_fraction"]))
    steps.append((f"hold {t['hold_s']:.0f} s (the bag stops swinging)", "pause", t["hold_s"], None))
    info["z_hold"] = z_hold
    # 2. carry over the cup centre, rising to the carry height: around the base first (reach and bearing
    #    interpolated: no shortcut near the base, where the arm cannot reach high), else the straight line
    q_lift = pl.sim.arm.q.copy()
    r0, b0, r1 = math.hypot(x, y), math.atan2(y, x), math.hypot(cx, cy)
    b1 = b0 + math.remainder(math.atan2(cy, cx) - b0, 2 * math.pi)
    n = max(1, int(math.ceil(max(abs(r1 - r0), abs(b1 - b0) * max(r0, r1), z_carry - z_hold) / (2 * t["step_m"]))))
    arc = [((r0 + (r1 - r0) * s) * math.cos(b0 + (b1 - b0) * s), (r0 + (r1 - r0) * s) * math.sin(b0 + (b1 - b0) * s),
            z_hold + (z_carry - z_hold) * min(1.0, 2 * s)) for s in (np.arange(1, n + 1) / n)]  # up in the first half
    qs, why = pl.line(arc, "over the cup", bag="hang")
    if qs is None:
        pl.sim.arm.q = q_lift.copy()
        sl = _steps_between((x, y, z_hold), (cx, cy, z_carry), 2 * t["step_m"])
        straight = [(px, py, z_hold + (z_carry - z_hold) * min(1.0, 2 * k / len(sl))) for k, (px, py, _) in enumerate(sl, 1)]
        qs, why2 = pl.line(straight, "over the cup (straight)", bag="hang")
        if qs is None:
            return {"ok": False, "info": info, "problem": f"{why} | {why2}"}
    steps.append(("over the cup", "move", qs, t["speed_fraction"]))
    steps.append((f"settle {t['settle_s']:.1f} s", "pause", t["settle_s"], None))
    # 3. lower centred: the bag goes in, the jaws stay above the rim
    qs, why = pl.line(_steps_between((cx, cy, z_carry), (cx, cy, z_in), t["step_m"]), "lower it in", bag="hang_low",
                     last_below=True)  # at least into_m in
    if qs is None:
        return {"ok": False, "info": info, "problem": why}
    steps.append(("lower the bag in", "move", qs, t["lower_speed_fraction"]))
    q_in = pl.sim.arm.q.copy()
    # 3b. dip it a few times (operator 2026-12-06): up teabag.dip_m and back down, centred, checked in the twin
    dip, n_dips = float(t.get("dip_m", 0.025)), int(t.get("dips", 2))
    if n_dips > 0 and dip > 0:
        qs_up, why_up = pl.line(_steps_between((cx, cy, z_in), (cx, cy, z_in + dip), t["step_m"]), "dip up", bag="hang_low")
        qs_dn, why_dn = (pl.line(_steps_between((cx, cy, z_in + dip), (cx, cy, z_in), t["step_m"]), "dip down",
                                 bag="hang_low") if qs_up is not None else (None, why_up))
        if qs_up is not None and qs_dn is not None:
            for k in range(n_dips):
                # each its own move (two blended small steps stalled the progress check on the real arm)
                steps.append((f"dip {k + 1}/{n_dips} up", "move", [qs_up[-1]], t["speed_fraction"]))
                steps.append((f"dip {k + 1}/{n_dips} down", "move", [qs_dn[-1]], t["speed_fraction"]))
        else:
            print(f"  no dipping: {why_dn}")
        pl.sim.arm.q = q_in.copy()
    # 4. J1 swing: the tab out past the rim (the string drapes over it); then down a little, open, up, look
    rr = math.hypot(*(pl.sim.model.tcp(q_in)[:2, 3]))
    d = cup.radius + t["out_past_rim_m"]
    delta = 2 * math.asin(min(1.0, d / (2 * max(rr, 1e-6))))
    tried = []
    for sgn in (1.0, -1.0):
        pl.sim.arm.q = q_in.copy()
        q_out = q_in[:7].copy()
        q_out[0] += sgn * delta
        bad = pl.check_move(q_out, "tab out past the rim")
        if bad:
            tried.append(bad)
            continue
        p = pl.sim.model.tcp(pl.sim.arm.q)[:3, 3]
        q_mid = pl.sim.arm.q.copy()
        found = None
        for f in (1.0, 2 / 3, 1 / 3, 0.0):  # down a little: as much of lower_outside_m as keeps the open jaws off the cup
            pl.sim.arm.q = q_mid.copy()
            qs_dn = []
            if f:
                down_pts = _steps_between(p, (p[0], p[1], p[2] - f * t["lower_outside_m"]), t["step_m"])
                qs_dn, bad = pl.line(down_pts, "down outside", bag="off")  # the bag is in the cup, the string over the rim
                if qs_dn is None:
                    tried.append(bad)
                    continue
            q_low = pl.sim.arm.q.copy()
            with contextlib.redirect_stdout(io.StringIO()):
                pl.sim.gripper(min(1.0, pl.sim.arm.state().gripper + t["release_open_frac"]))  # let go: the jaws open
            q_open = pl.sim.arm.q.copy()
            if hit := pl.scene._hits(pl.sim, [q_open], pl.keep):
                tried.append(f"let go {f * t['lower_outside_m'] * 100:.0f} cm down: {hit}")
                continue
            ups = [q for q in reversed(qs_dn[:-1])] + [q_out]  # straight back up the way it came down
            bad = next((b for b in (pl.check_move(q, "up, outside the cup") for q in ups) if b), "")
            if bad:
                tried.append(bad)
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                r = scene.go_view(pl.cfg, pl.sim)
            if not r.get("ok"):
                tried.append(f"back to look: {'; '.join(r.get('problems', [])) or r.get('status')}")
                continue
            found = (qs_dn, q_low, ups)
            break
        if found is None:
            continue
        qs_dn, q_low, ups = found
        steps += [("tab out past the rim", "move", [q_out], t["lower_speed_fraction"])]
        if qs_dn:
            steps += [("down outside", "move", qs_dn, t["lower_speed_fraction"])]
        steps += [("let go of the tab", "release", t["release_open_frac"], None),
                  ("up, outside the cup", "move", [q[:7].copy() for q in ups], t["speed_fraction"]),
                  ("back to look", "look", None, None)]
        tip = pl.sim.model.tcp(q_low)[:3, 3]
        info.update(out_side="+" if sgn > 0 else "-", swing_deg=math.degrees(sgn * delta),
                    release_at=tuple(float(v) for v in tip),
                    release_from_centre=float(math.hypot(tip[0] - cx, tip[1] - cy)))
        return {"ok": True, "steps": steps, "info": info}
    return {"ok": False, "info": info, "problem": " | ".join(tried)}


def plan_teabag(cfg: dict, sim, q_start, tab: Tab, cup, hang: float, others=()) -> dict:
    """The whole run in the twin from q_start (8 joints): open, above, hover, down to the tab, grip, straight up,
    hold, over the cup, lower, out past the rim, down, open, up, look. {ok, steps, info} or {ok: False, problem}."""
    t = tcfg(cfg)
    pl = Planner(cfg, sim, cup, others, hang)
    sim.arm.q = np.asarray(q_start, float).copy()
    g = cfg["grasp"]
    open_frac = min(1.0, max(t["open_mm"], tab.width * 1000 + t["open_margin_mm"]) / g["max_open_mm"])
    sim.gripper(open_frac)
    gr = plan_grasp_tab(pl, tab)
    if not gr["ok"]:
        return {"ok": False, "problem": gr["problem"], "info": {}}
    steps = [(gr["moves"][0][0], "move", [gr["moves"][0][1]], None),
             (f"open the jaws to {open_frac * g['max_open_mm']:.0f} mm", "gripper", open_frac, None),
             ("hover, down to the tab", "move", [q for _, q in gr["moves"][1:]], t["lower_speed_fraction"]),
             ("grip the tab", "grip", None, None)]
    sim.gripper(t["close_frac"])
    z_grip = float(sim.model.tcp(sim.arm.q)[2, 3])
    pp = plan_place(pl, tab.xy, z_grip)
    info = {**pp.get("info", {}), "tilt": gr["tilt"], "dz": gr["dz"], "yaw": gr["yaw"], "open_frac": open_frac}
    if not pp["ok"]:
        return {"ok": False, "problem": pp["problem"], "info": info}
    return {"ok": True, "steps": steps + pp["steps"], "info": info}


def describe_plan(p: dict) -> str:
    i = p.get("info", {})
    lines = []
    if "z_carry" in i:
        lines.append(f"  bag hangs {i['hang'] * 100:.1f} cm; tab lifted to {i.get('z_hold', i['z_carry']) * 100:.1f} cm and held, "
                     f"carried at {i['z_carry'] * 100:.1f} cm (model), lowered to {i['z_in'] * 100:.1f} cm; this cup "
                     f"position allows up to {i['max_hang'] * 100:.1f} cm of hang")
    if "tilt" in i:
        how = "gripper-down" if not i["tilt"] else f"tilted {i['tilt']:.0f} deg outward (raised {i['dz'] * 1000:.0f} mm)"
        lines.append(f"  grasp: {how}, jaws {math.degrees(i['yaw']):.0f} deg, open {i['open_frac'] * 50:.0f} mm")
    if "release_at" in i:
        x, y, z = i["release_at"]
        lines.append(f"  release: J1 swing {i['swing_deg']:+.0f} deg, tab let go at ({x * 100:.1f}, {y * 100:.1f}, "
                     f"{z * 100:.1f}) cm, {i['release_from_centre'] * 100:.1f} cm from the cup centre")
    for s in p.get("steps", []):
        name, kind = s[0], s[1]
        lines.append(f"    - {name}" + (f" ({len(s[2])} waypoints)" if kind == "move" else ""))
    if not p.get("ok"):
        lines.append(f"  NOT POSSIBLE: {p.get('problem')}")
    return "\n".join(lines)


# -- the command -----------------------------------------------------------------------------------------------------

def find_cup(cfg: dict, r: dict, name: str = "cup", xy=None) -> Cup | None:
    """The cup at its known size (into.known_containers.<name>): from --cup-xy, else the best substantial detection
    (rim-circle centre), else the detector's box alone (scene._container_from_2d, a transparent cup)."""
    from robot_pick.app import scene

    known = (cfg.get("into", {}).get("known_containers") or {}).get(name) or {"height_m": 0.09, "diameter_m": 0.08}
    h, dia = float(known["height_m"]), float(known["diameter_m"])
    if xy is not None:
        return Cup(np.array([xy[0], xy[1], h / 2]), h, dia / 2)
    words = [name, *((cfg["detect"].get("aliases") or {}).get(name) or [])]
    cands = [o for _, o in r.get("objects", []) if o is not None and any(w == o.label or w in o.label.split() for w in words)
             and o.n_points >= 1000 and 0.55 * h <= o.top_z <= 1.3 * h and 0.5 * dia <= max(o.size[:2]) <= 1.8 * dia]
    if cands:
        o = max(cands, key=lambda o: (o.label == name, o.score))
        fit = scene._rim_centre(o, dia / 2)
        c = fit if fit is not None else o.centroid[:2]
    else:
        o = scene._container_from_2d(cfg, r, name)
        if o is None:
            return None
        c = o.centroid[:2]
    return Cup(np.array([float(c[0]), float(c[1]), h / 2]), h, dia / 2)


def _obstacles(cfg: dict, r: dict, cup: Cup, tab: Tab, bag) -> list:
    """The other objects' keep-out boxes (scene._keepouts' filters: the jaws seen from look, one-camera phantoms),
    without the cup (a cylinder of its own), the tea bag and its tab (they are what is picked)."""
    from robot_pick.app import scene

    t = tcfg(cfg)
    objs = [o for _, o in r.get("objects", []) if o is not None]
    saved = {k: scene.PICK_CONTEXT.get(k) for k in ("others", "container", "container_src")}
    scene.PICK_CONTEXT.update(others=objs, container=None, container_src=None)
    try:
        boxes = scene._keepouts(cfg, None, "out")
    finally:
        scene.PICK_CONTEXT.update(saved)
    near = [tab.xy] + ([np.asarray(bag).mean(axis=0)] if bag is not None else [])
    out = []
    for k in boxes:
        _, cx, cy, _, _, _, _, label = k
        if _has(label, t["bag_words"]) or _has(label, t["tab_words"]):
            continue
        if math.hypot(cx - cup.centroid[0], cy - cup.centroid[1]) < cup.radius + 0.02:
            continue
        if any(math.hypot(cx - p[0], cy - p[1]) < 0.03 for p in near):
            continue
        out.append(k)
    return out


def run_plan(cfg: dict, safe, p: dict) -> int:
    """Execute a checked plan on the arm: each move as the joint targets the twin reached (one blended motion per
    step with motion.blend), the grip, the pauses."""
    from robot_pick.app import blend, scene

    for name, kind, payload, frac in p["steps"]:
        print(f"\n--- {name}")
        vd.status("close" if kind == "grip" else name)
        if kind == "move":
            n = len(payload)
            res = blend.run(cfg, safe, name, [(lambda a, q=q, k=k: a.move_to_joints(q, label=f"{name} {k + 1}/{n}"))
                                              for k, q in enumerate(payload)], fraction=frac)
        elif kind == "gripper":
            res = safe.gripper(float(payload))
        elif kind == "grip":
            res = grip_tab(safe, cfg)
            if res.get("ok") and not res.get("holding"):
                print("  the jaws closed further than a tab allows: probably missed it. Going on (the gap cannot tell "
                      "for sure); watch the lift")
        elif kind == "pause":
            time.sleep(float(payload))
            res = {"ok": True}
        elif kind == "release":
            res = safe.gripper(min(1.0, safe.arm.state().gripper + float(payload)))
        elif kind == "look":
            res = blend.run(cfg, safe, name, [lambda a: scene.go_view(cfg, a)])
        else:
            res = {"ok": False, "status": f"unknown step kind {kind}"}
        if not res.get("ok"):
            print(f"tea bag stopped at '{name}': {res.get('status')} {res.get('problems', '')}".rstrip()
                  + "\n  the arm holds where it is: the operator decides (arm-gripper 1 --real opens the jaws)")
            return 1
    print("\ntea bag: in the cup, tab outside")
    vd.status("done", in_cup="tea bag", result="tea bag: in the cup, tab outside")
    return 0


def cmd_teabag(cfg: dict, args) -> int:
    """Look, find the cup and the tea bag's green tab, plan the whole run in the twin, then (with --real) run it."""
    from robot_pick.app import blend, scene

    t = tcfg(cfg)
    scene._SPEEDS["descent"] = cfg["grasp"].get("descent_speed_fraction", 0.10)
    if cfg["detect"].get("ignore_tall_near_xy_r"):
        scene._IGNORE_NEAR["xyr"] = cfg["detect"]["ignore_tall_near_xy_r"]
    xy = None
    if args.cup_xy:
        xy = [float(v) / 100 for v in args.cup_xy.split(",")]
    safe = scene._safe(cfg, args.real)
    sc = scene.Scene(cfg, backend=args.backend, rerun=args.rerun)
    vd.watch(safe)  # each executed move drawn as it runs
    vd.status("look", item="tea bag", items=["tea bag"], into=args.into, mode="REAL arm" if args.real else "SIMULATED (twin only)")
    try:
        if args.real:
            if not blend.run(cfg, safe, "look", [lambda a: scene.go_view(cfg, a)]).get("ok"):
                return 1
        else:
            print("SIMULATED: observing from where the real arm is now; the moves are planned and checked in the twin only")
        if sc.self_mask is not None and abs(safe.arm.state().gripper - sc.mask_gripper) > 0.05:
            safe.gripper(sc.mask_gripper)  # the jaws where the self mask was made: not seen as an object
        r = sc.observe(scene._prompts(cfg, list(t["prompts"]) + [args.into]))
        scene.print_observation(r)
        cup = find_cup(cfg, r, args.into, xy)
        if cup is None:
            print(f"tea bag stopped: no {args.into!r} located (give --cup-xy X,Y in cm)")
            return 1
        print(f"{args.into}: ({cup.centroid[0] * 100:.1f}, {cup.centroid[1] * 100:.1f}) cm, rim {cup.top_z * 100:.1f} cm, "
              f"{2 * cup.radius * 100:.1f} cm across" + (" (--cup-xy)" if xy else ""))
        vd.cup(cup, args.into)
        tab, bag, how = find_tab(cfg, r)
        if tab is None:
            print(f"tea bag stopped: no tab found ({how}); see the live view")
            return 1
        print(tab.describe())
        hang, why = hang_from(t, tab, bag)
        print(f"  the bag hangs {why} below the tab")
        sim = scene._sim(cfg)
        q0 = np.asarray(safe.arm.state().q, float)
        p = plan_teabag(cfg, sim, q0, tab, cup, hang, _obstacles(cfg, r, cup, tab, bag))
        print("plan (every move checked in the twin):\n" + describe_plan(p))
        vd.steps_plan(sim, q0, p.get("steps", []), p["ok"])  # the checked run, drawn
        vd.status("plan", result="plan: every move passes the twin check" if p["ok"] else f"plan: {p.get('problem')}")
        if not p["ok"]:
            return 1
        if not args.real:
            print("SIMULATED: the whole run passes the twin checks; add --real to run it")
            return 0
        return run_plan(cfg, safe, p)
    finally:
        sc.close()


def add_commands(sub) -> None:
    tb = sub.add_parser("teabag", help="pick the tea bag by its green tab, lower the bag into the cup, the tab outside "
                        "the rim. Planned and checked in the twin; moves only with --real")
    tb.add_argument("--into", default="cup")
    tb.add_argument("--cup-xy", default=None, help="the cup's centre 'X,Y' in cm (BASE) instead of detecting it")
    tb.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"])
    tb.add_argument("--real", action="store_true")
    tb.add_argument("--rerun", action="store_true")


COMMANDS = {"teabag": cmd_teabag}
