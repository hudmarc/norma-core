"""Demo layer over Rerun: one clean layout (blueprint), a task status panel, the checked plan, the gripper force
plots and a live arm twin, so a viewer sees at a glance what the robot sees, thinks and does.

Every public function is a no-op until `enable()` ran (from viz.init) and never raises: scene.py calls them as
one-liners. No top-level `import rerun`, so importing this module costs nothing when Rerun is off.

Entities (BASE frame under world/, like viz.py):
  status                 TextDocument: item, phase, attempt n/N, in-cup count, last result, legend
  log                    TextLog: one line per phase change and result
  plots/jaw/gap_mm       jaw gap (mm), 10 Hz from the live thread
  plots/force/cap_pct    commanded grip force cap (% servo torque)
  plots/force/load_pct   gripper servo load (%, telemetry log)
  world/plan/path        the twin-checked pick (check_chain), with its waypoints
  world/plan/keepouts    the keep-out boxes the check used (translucent red)
  world/plan/grasp       the chosen grasp: jaw marker + approach arrow
  world/plan/release     the release path and point over the rim
  world/cup              the container at its known size
  world/target           the object being picked
"""
from __future__ import annotations

import functools
import math
import os
import re
import threading
import time

import numpy as np

_on = False
_lock = threading.RLock()
_live: threading.Thread | None = None

PHASES = ["scan", "look", "plan", "approach", "descend", "close", "lift", "carry", "release", "check"]
STEP_PHASE = {  # step names in scene.py -> phase shown
    "turn the jaws": "approach", "open": "approach", "hover": "approach", "descend": "descend", "last cm": "descend",
    "close": "close", "lift": "lift", "up to carry height": "carry", "over the container": "carry",
    "carry it over the container": "carry", "up to the look posture": "carry", "over the rim": "carry",
    "lower it in": "release", "let go": "release", "up": "retreat", "away": "retreat", "up, back to look": "retreat",
}
PHASE_TEXT = {
    "scan": "sweeping the camera over the table", "look": "looking: stereo depth + detector",
    "plan": "planning: every move checked in the twin first", "approach": "moving above the object",
    "descend": "descending slowly onto it", "close": "closing the jaws with the force capped",
    "lift": "lifting it", "carry": "carrying it to the cup", "release": "letting go over the rim",
    "retreat": "moving away from the cup", "check": "checking the table for leftovers", "done": "task finished",
}
COLOURS = {  # label substring -> RGB (first match wins)
    "blueberry": [70, 110, 255], "red currant": [255, 70, 150], "currant": [255, 70, 150],
    "strawberry": [235, 35, 50], "raspberry": [220, 40, 110], "cup": [235, 235, 235], "tea": [205, 160, 95],
    "tab": [60, 210, 90], "label": [60, 210, 90],
}
OTHER = [255, 170, 40]
PLAN_ENTITIES = ["world/plan/path", "world/plan/path/waypoints", "world/plan/keepouts", "world/plan/grasp",
                 "world/plan/grasp/approach", "world/plan/release", "world/plan/release/point",
                 "world/plan/release/drop", "world/target"]  # one pick's drawing: cleared when the next starts
S = {"items": [], "into": "cup", "mode": "", "item": None, "attempt": "", "phase": None, "in_cup": [],
     "result": "", "t0": None, "cap": 0.0, "max_open_mm": 50.0, "telemetry": None}


_STRICT = os.environ.get("ROBOT_PICK_VIZ_STRICT") == "1"  # tests/replay: let drawing errors through


def _guard(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        if not _on:
            return None
        try:
            return fn(*a, **k)
        except Exception:  # drawing must never stop the robot
            if _STRICT:
                raise
            return None
    return run


def colour_of(label: str | None) -> list[int]:
    s = (label or "").lower()
    return next((c for k, c in COLOURS.items() if k in s), OTHER)


# -- layout --------------------------------------------------------------------------------------------------------

def blueprint():
    import rerun as rr
    import rerun.blueprint as rrb

    recent = rrb.VisibleTimeRange("log_time", start=rrb.TimeRangeBoundary.cursor_relative(seconds=-45.0),
                                  end=rrb.TimeRangeBoundary.cursor_relative())
    view3d = rrb.Spatial3DView(
        name="3D: arm twin, point cloud, plan", origin="world",
        contents=["+ world/**", "- world/camera/image/depth"],
        background=[18, 20, 26],
        line_grid=rrb.LineGrid3D(visible=True, spacing=0.05, color=[90, 90, 100, 60]),
        eye_controls=rrb.EyeControls3D(position=[0.55, -0.55, 0.45], look_target=[0.16, 0.0, 0.03],
                                       eye_up=[0.0, 0.0, 1.0]))
    camera = rrb.Spatial2DView(name="Camera: what the detector found", origin="world/camera/image",
                               contents=["+ $origin", "+ $origin/detections"])
    depth = rrb.Spatial2DView(name="Stereo depth", origin="views/depth")
    pair = rrb.Spatial2DView(name="Detector: left | right", origin="views/detections")
    jaw = rrb.TimeSeriesView(name="Jaw gap (mm)", origin="plots/jaw", time_ranges=[recent],
                             axis_y=rrb.ScalarAxis(range=(0.0, 52.0)), plot_legend=rrb.PlotLegend(visible=False))
    force = rrb.TimeSeriesView(name="Grip force: cap and load (% torque)", origin="plots/force", time_ranges=[recent],
                               plot_legend=rrb.PlotLegend(corner="LeftTop", visible=True))
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(view3d, rrb.Horizontal(jaw, force), row_shares=[3, 1]),
            rrb.Vertical(rrb.TextDocumentView(name="Task", origin="status"), camera,
                         rrb.Tabs(depth, pair, active_tab=0),
                         rrb.TextLogView(name="Events", origin="log"), row_shares=[1.5, 1.6, 1.3, 0.8]),
            column_shares=[3, 2]),
        rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
        auto_views=False, auto_layout=False)


def enable(send_blueprint: bool = True) -> None:
    """After rr.init and its sink (viz.init): turn the helpers on, send the layout, log the static styling."""
    global _on
    try:
        import rerun as rr
    except Exception:
        return
    _on = True
    try:  # ROBOT_PICK_RERUN_LAYOUT=0: keep the viewer's own layout (the panels and plots are still logged)
        if send_blueprint and os.environ.get("ROBOT_PICK_RERUN_LAYOUT", "1") != "0":
            rr.send_blueprint(blueprint(), make_active=True, make_default=True)
    except Exception:
        pass
    _static()
    _status_doc()


@_guard
def _static() -> None:
    import rerun as rr

    rr.log("plots/jaw/gap_mm", rr.SeriesLines(colors=[[80, 200, 255]], widths=[2.5], names=["jaw gap mm"]), static=True)
    rr.log("plots/force/cap_pct", rr.SeriesLines(colors=[[255, 170, 40]], widths=[2.5], names=["force cap %"]), static=True)
    rr.log("plots/force/load_pct", rr.SeriesLines(colors=[[235, 60, 90]], widths=[1.5], names=["servo load %"]), static=True)
    # the camera frustum in 3D: a small image plane, not one the size of the table
    rr.log("world/camera/image", rr.Pinhole.from_fields(image_plane_distance=0.06), static=True)


# -- status --------------------------------------------------------------------------------------------------------

def _fmt_time(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _status_md() -> str:
    ph, item = S["phase"], S["item"]
    lines = []
    if S["mode"]:
        lines.append(f"*{S['mode']}*")
    if item:
        att = f" (attempt {S['attempt']})" if S["attempt"] else ""
        lines.append(f"## Picking: **{item}**{att}")
    else:
        lines.append("## " + ("Task finished" if ph == "done" else "Getting ready"))
    if ph:
        extra = f", force cap {S['cap']:.0f} %" if ph == "close" and S["cap"] else ""
        lines.append(f"### {ph.upper()}: {PHASE_TEXT.get(ph, '')}{extra}")
    lines.append(" > ".join(f"**[{p.upper()}]**" if p == ph else p for p in PHASES))
    if S["items"]:
        lines += ["", "| item | state |", "|---|---|"]
        for it in S["items"]:
            if it in S["in_cup"]:
                st = f"in the {S['into']}"
            elif it == item:
                st = f"now: {ph or ''}" + (f" (attempt {S['attempt']})" if S["attempt"] else "")
            else:
                st = S.get("seen", {}).get(it, "waiting")
            lines.append(f"| {it} | {st} |")
        lines.append("")
        lines.append(f"**In the {S['into']}: {len([i for i in S['items'] if i in S['in_cup']])} / {len(S['items'])}**"
                     + (f"  -  elapsed {_fmt_time(time.time() - S['t0'])}" if S["t0"] else ""))
    if S["result"]:
        lines += ["", f"Last: {S['result']}"]
    lines += ["", "---", "Legend (3D): green line = the pick checked in the twin before moving; cyan line = the move "
              "running now (grey: earlier ones); red boxes = keep-outs; yellow = chosen grasp + target; white "
              "cylinder = the cup; orange = release path, yellow dot = release point; boxes coloured by fruit "
              "(blue blueberry, red strawberry, pink red currant)."]
    return "\n".join(lines)


@_guard
def _status_doc() -> None:
    import rerun as rr

    rr.log("status", rr.TextDocument(_status_md(), media_type=rr.MediaType.MARKDOWN))


@_guard
def event(text: str, level: str = "INFO") -> None:
    import rerun as rr

    rr.log("log", rr.TextLog(text, level=level))


@_guard
def status(phase: str | None = None, *, item: str | None = None, attempt: str | None = None,
           result: str | None = None, items: list | None = None, into: str | None = None, mode: str | None = None,
           in_cup: str | None = None, left: list | None = None) -> None:
    """Partial update of the task panel. phase may be a scene.py step name ("hover", "let go"): it is mapped."""
    import rerun as rr

    with _lock:
        if items is not None:
            S["items"], S["in_cup"], S["t0"] = list(items), [], time.time()
        if into:
            S["into"] = into
        if mode:
            S["mode"] = mode
        new_item = item is not None and item != S["item"]
        if item is not None:
            S["item"] = item
        if attempt is not None:
            S["attempt"] = attempt
        if in_cup and in_cup not in S["in_cup"]:
            S["in_cup"].append(in_cup)
        if left is not None:  # the check: still on the table = not in the cup
            S["in_cup"] = [i for i in S["in_cup"] if i not in left]
        changed = False
        new_item = new_item or (attempt is not None and attempt != S.get("_att_drawn"))  # a retry: redraw too
        if attempt is not None:
            S["_att_drawn"] = attempt
        if phase is not None:
            ph = STEP_PHASE.get(phase, phase)
            changed = ph != S["phase"]
            S["phase"] = ph
            if ph in ("scan", "look", "plan", "approach", "descend", "release", "retreat", "check", "done"):
                S["cap"] = 0.0  # jaws open or empty: no force cap (it stays from the close while holding)
            if ph == "done":
                S["item"], S["attempt"] = None, ""
        if result is not None:
            S["result"] = result
    if new_item:  # a new pick: the last one's plan goes
        for e in PLAN_ENTITIES:
            rr.log(e, rr.Clear(recursive=False))
    if changed or new_item:
        event(f"{(S['item'] or '').upper() or 'TASK'}: {S['phase']}"
              + (f" (attempt {S['attempt']})" if S["attempt"] else ""))
    if result:
        bad = re.search(r"\b(stopped|not|fail\w*|miss\w*|blocked|no)\b", result.lower()) and "nothing" not in result.lower()
        event(result, "WARN" if bad else "INFO")
    _status_doc()


# -- gripper force -------------------------------------------------------------------------------------------------

@_guard
def grip(cap: float | None = None, load: float | None = None, gap_mm: float | None = None) -> None:
    """The commanded force cap (% torque) from now on; a load reading (%); a jaw gap (mm). Logged at once (the
    live thread keeps the cap line going at 10 Hz)."""
    import rerun as rr

    if cap is not None:
        S["cap"] = float(cap)
        rr.log("plots/force/cap_pct", rr.Scalars(float(cap)))
        _status_doc()
    if load is not None and math.isfinite(load):
        rr.log("plots/force/load_pct", rr.Scalars(float(load)))
    if gap_mm is not None:
        rr.log("plots/jaw/gap_mm", rr.Scalars(float(gap_mm)))


# -- the plan ------------------------------------------------------------------------------------------------------

def _box_parts(objs):
    c = [[o.centroid[0], o.centroid[1], o.top_z / 2] for o in objs]
    h = [[o.size[0] / 2, o.size[1] / 2, max(o.size[2], 0.002) / 2] for o in objs]
    return c, h


@_guard
def objects(objs) -> None:
    """Colour the observation's 3D boxes (world/objects, logged by Scene._log_rerun) by fruit; the item being
    picked labelled TARGET and drawn thicker. objs: [(db_id, ObjectObs)]."""
    import rerun as rr

    item = (S["item"] or "").lower()
    cols, labels, radii = [], [], []
    for i, o in objs:
        lab = (o.label or "").lower()
        hit = bool(item) and bool(lab) and (lab in item or item in lab)
        cols.append(colour_of(o.label))
        labels.append(("TARGET " if hit else "") + f"{o.label} #{i}")
        radii.append(0.0025 if hit else 0.001)
    if objs:
        rr.log("world/objects", rr.Boxes3D.from_fields(colors=cols, labels=labels, radii=radii))


@_guard
def frame(L, depth, K, T_bc, dets=None) -> None:
    """One camera frame into the camera / depth panels (world/camera, its image, depth and 2D boxes, views/depth),
    without the point cloud: a scan frame, or the look over the cup before letting go."""
    import cv2
    import rerun as rr

    from robot_pick.perception.views import depth_colour

    rr.log("world/camera", rr.Transform3D(translation=T_bc[:3, 3], mat3x3=T_bc[:3, :3]))
    rr.log("world/camera/image", rr.Pinhole(image_from_camera=K, resolution=[L.shape[1], L.shape[0]]))
    rr.log("world/camera/image", rr.Image(cv2.cvtColor(L, cv2.COLOR_BGR2RGB)))
    d = np.where(np.isfinite(depth) & (depth > 0) & (depth < 0.6), depth, 0).astype(np.float32)
    rr.log("world/camera/image/depth", rr.DepthImage(d, meter=1.0))
    rr.log("views/depth", rr.Image(cv2.cvtColor(depth_colour(depth), cv2.COLOR_BGR2RGB)))
    left = [d_ for c, d_ in (dets or []) if c == "L"]
    if left:
        lab = [d_.phrase or d_.label for d_ in left]
        rr.log("world/camera/image/detections", rr.Boxes2D(
            array=[list(d_.box) for d_ in left], array_format=rr.Box2DFormat.XYXY,
            colors=[colour_of(x) for x in lab], labels=[f"{x} {d_.score:.2f}" for x, d_ in zip(lab, left)]))
    else:  # no detections for this frame (the rim look): no stale boxes over it
        rr.log("world/camera/image/detections", rr.Clear(recursive=False))


@_guard
def scan_views(views, merged) -> None:
    """After the sweep (scan.log_rerun): the frame that located the most objects into the camera panels (the
    still look is skipped when the sweep found everything), and the merged boxes coloured by fruit."""
    import rerun as rr

    if views:
        v = max(views, key=lambda v: sum(o is not None for o in v.get("located", [])))
        frame(v["L"], v["depth"], v["K"], v["T_bc"], v.get("dets"))
    if merged:
        rr.log("world/scan/objects", rr.Boxes3D.from_fields(colors=[colour_of(m.obs.label) for m in merged]))


@_guard
def keepouts(keep) -> None:
    """scene._keepouts tuples: ("box", cx, cy, yaw, hl, hw, top, name) / ("wall", cx, cy, r_in, r_out, top, name)."""
    import rerun as rr

    boxes = [k for k in keep if k[0] == "box"]
    if boxes:
        rr.log("world/plan/keepouts", rr.Boxes3D(
            centers=[[k[1], k[2], k[6] / 2] for k in boxes], half_sizes=[[k[4], k[5], k[6] / 2] for k in boxes],
            rotation_axis_angles=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=k[3]) for k in boxes],
            colors=[[255, 50, 50, 55]] * len(boxes), fill_mode="solid",
            labels=[f"keep-out: {k[7]}" for k in boxes], show_labels=False))
    else:
        rr.log("world/plan/keepouts", rr.Clear(recursive=False))


@_guard
def chain(cfg: dict, sim, target=None, keep=None) -> None:
    """The pick check_chain just passed in the twin: the tool path of its moves (sim.paths since the last
    'above it'), the waypoints labelled, and the keep-outs it was checked against (keep: list or callable)."""
    import rerun as rr

    paths = list(sim.paths)
    start = max((k for k, p in enumerate(paths) if p.get("label") == "above it"), default=None)
    if start is None:
        return
    seg = paths[start:]
    pts = [p["tcp_path_m"] for p in seg if len(p.get("tcp_path_m", [])) >= 2]
    if pts:
        rr.log("world/plan/path", rr.LineStrips3D(pts, colors=[[60, 255, 140]] * len(pts), radii=0.0018))
        ends = [p["tcp_path_m"][-1] for p in seg if p.get("tcp_path_m")]
        rr.log("world/plan/path/waypoints", rr.Points3D(ends, colors=[60, 255, 140], radii=0.004,
                                                         labels=[p.get("label") or "" for p in seg if p.get("tcp_path_m")],
                                                         show_labels=False))
    k = keep() if callable(keep) else keep
    if k is not None:
        keepouts(k)
    if target is not None:
        _target(target)
    event(f"plan: {len(seg)} moves checked in the twin" + (f", {len([x for x in (k or []) if x[0] == 'box'])} keep-outs"
                                                          if k is not None else ""))


@_guard
def _target(o) -> None:
    import rerun as rr

    c, h = _box_parts([o])
    h = [[x + 0.004 for x in h[0]]]
    rr.log("world/target", rr.Boxes3D(centers=c, half_sizes=h,
                                      rotation_axis_angles=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=float(getattr(o, "yaw", 0.0) or 0.0))],
                                      colors=[[255, 230, 40]], radii=0.002, labels=[f"TARGET {o.label}"]))


@_guard
def grasp(plan, o=None, max_open_mm: float | None = None) -> None:
    """The chosen grasp: two jaw plates (open as planned) across the closing direction at the grasp height,
    a bar joining them, and the approach arrow from the hover height."""
    import rerun as rr

    m = (max_open_mm or S["max_open_mm"]) / 1000
    half = max(plan.open_frac * m, plan.width_m) / 2
    p = np.array([plan.x, plan.y, plan.z_grasp])
    try:  # the pick's own tool pose (tilted outward when out of gripper-down reach): x = closing, +y = approach
        from robot_pick.app.scene import _pose

        T = _pose(plan.x, plan.y, plan.z_grasp, plan.yaw)
        d, u = T[:3, 0], -T[:3, 1]
    except Exception:
        d, u = np.array([math.cos(plan.yaw), math.sin(plan.yaw), 0.0]), np.array([0.0, 0.0, 1.0])
    up = u * 0.035
    a, b = p + d * half, p - d * half
    rr.log("world/plan/grasp", rr.LineStrips3D([[a + up, a], [b + up, b], [a + up, b + up]],
                                               colors=[[255, 230, 40]] * 3, radii=0.0022))
    reach = plan.z_hover - plan.z_grasp + 0.03
    rr.log("world/plan/grasp/approach", rr.Arrows3D(origins=[p + u * reach], vectors=[-u * reach],
                                                    colors=[[255, 230, 40, 160]], radii=0.0012,
                                                    labels=[f"grasp: {plan.width_m * 100:.1f} cm across"]))
    if o is not None:
        _target(o)


@_guard
def forget_scan() -> None:
    """The sweep's boxes off the 3D view: the map changed (a moved cup left ghost cups at its old places)."""
    import rerun as rr

    rr.log("world/scan", rr.Clear(recursive=True))


@_guard
def cup(container, name: str | None = None) -> None:
    """The container at its known size (centre fitted to the rim), with its rim drawn as a ring."""
    import rerun as rr

    if container is None:
        return
    cx, cy = float(container.centroid[0]), float(container.centroid[1])
    h = float(container.top_z)
    dia = 2 * float(container.radius) if getattr(container, "radius", None) else \
        float(max(container.size[0], container.size[1]))
    rr.log("world/cup", rr.Cylinders3D(centers=[[cx, cy, h / 2]], lengths=[h], radii=[dia / 2],
                                       colors=[[235, 235, 245, 45]], fill_mode="solid",
                                       labels=[f"{name or S['into']} {dia * 100:.0f} x {h * 100:.0f} cm"]))
    a = np.linspace(0, 2 * math.pi, 64)
    ring = np.c_[cx + dia / 2 * np.cos(a), cy + dia / 2 * np.sin(a), np.full_like(a, h)]
    rr.log("world/cup/rim", rr.LineStrips3D([ring], colors=[[235, 235, 245]], radii=0.0015))


@_guard
def release(sim, q_from, qs, container=None) -> None:
    """The release over the rim: the tool path through the joint targets qs (joint-interpolated, as the arm moves)
    from q_from, and the release point (the end of the second move: over the rim)."""
    import rerun as rr

    model = sim.model
    q0 = np.asarray(q_from, float)
    strips, ends = [], []
    for q in qs:
        q1 = np.asarray(q, float)
        strips.append([model.tcp(q0 + s * (q1 - q0))[:3, 3] for s in np.linspace(0, 1, 12)])
        ends.append(strips[-1][-1])
        q0 = q1
    rr.log("world/plan/release", rr.LineStrips3D(strips, colors=[[255, 150, 40]] * len(strips), radii=0.0018))
    if len(ends) >= 2:
        p = ends[1]
        rr.log("world/plan/release/point", rr.Points3D([p], colors=[255, 230, 40], radii=0.007,
                                                        labels=["release over the rim"]))
        rr.log("world/plan/release/drop", rr.Arrows3D(origins=[p], vectors=[[0, 0, -0.05]],
                                                      colors=[[255, 230, 40, 160]], radii=0.0012))
    if container is not None:
        cup(container)


@_guard
def steps_plan(sim, q_start, steps, ok: bool = True) -> None:
    """A whole checked run as (name, kind, payload, ...) steps (teabag.plan_teabag): the tool path through every
    'move' step's joint waypoints (joint-interpolated), each step's end labelled."""
    import rerun as rr

    model = sim.model
    q0 = np.asarray(q_start, float)
    strips, ends, labels = [], [], []
    for s in steps:
        if s[1] != "move":
            continue
        pts = []
        for q in s[2]:
            q1 = np.asarray(q, float)
            if len(q1) < len(q0):
                q1 = np.r_[q1, q0[len(q1):]]
            pts += [model.tcp(q0 + a * (q1 - q0))[:3, 3] for a in np.linspace(0, 1, 8)]
            q0 = q1
        if len(pts) >= 2:
            strips.append(pts)
            ends.append(pts[-1])
            labels.append(s[0])
    col = [60, 255, 140] if ok else [255, 60, 60]
    rr.log("world/plan/path", rr.LineStrips3D(strips, colors=[col] * len(strips), radii=0.0018))
    rr.log("world/plan/path/waypoints", rr.Points3D(ends, colors=col, radii=0.004, labels=labels, show_labels=False))
    event(f"plan: {len(strips)} moves checked in the twin")


# -- live: the arm twin and the gripper plots -----------------------------------------------------------------------

def watch(safe) -> None:
    """Draw this SafeArm's executed paths (viz.log_motion) as they are planned, run and finish. Keeps an existing
    on_path (the agent API sets its own)."""
    try:
        if getattr(safe, "on_path", None) is None:
            safe.on_path = lambda _p, s=safe: _draw_motion(s)
    except Exception:
        pass


@_guard
def _draw_motion(safe) -> None:
    from robot_pick.app import viz

    viz.log_motion(safe.current_path(), list(safe.paths)[-6:])


def _tail_load(path, window: float = 0.6) -> float:
    """Median gripper (motor 8) load in % over the last `window` s of the telemetry log: a small tail read."""
    import json

    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - 40_000))
        lines = f.read().decode(errors="ignore").splitlines()[1:]
    now, out = time.time(), []
    for line in reversed(lines):
        if '"servo"' not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("t", 0) < now - window:
            break
        out += [m["load"] for m in r.get("m", []) if m.get("id") == 8 and "load" in m]
    return sorted(out)[len(out) // 2] / 10 if out else float("nan")


def start_live(arm, cfg: dict, hz: float | None = None) -> None:
    """One daemon thread (per process) that follows the arm at <= 10 Hz: the twin meshes, the jaw gap, the force
    cap line and (every 5th tick, if the telemetry log is there) the servo load. Read-only: GET /arms."""
    global _live
    if not _on or os.environ.get("ROBOT_PICK_RERUN_LIVE", "1") == "0":  # =0: no live thread (run `arm-twin` instead)
        return
    try:
        with _lock:
            if _live is not None and _live.is_alive():
                return
            g = cfg.get("grasp", {})
            S["max_open_mm"] = float(g.get("max_open_mm", 50))
            from robot_pick import ROOT

            tj = g.get("telemetry_jsonl")
            S["telemetry"] = (ROOT / tj) if tj else None
            hz = min(10.0, float(hz or (cfg.get("viz", {}) or {}).get("live_hz", 10.0)))
            api = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1")
            _live = threading.Thread(target=_live_loop, args=(arm, api.rsplit("/api/", 1)[0], 1.0 / hz),
                                     name="rerun-live", daemon=True)
            _live.start()
    except Exception:
        pass


def _live_loop(arm, base: str, period: float) -> None:
    import rerun as rr

    from robot_pick.app import viz

    twin, q_last, back, n = None, None, period, 0
    while _on:  # a daemon: ends with the process (or when the helpers are switched off)
        t = time.monotonic()
        try:
            if twin is None:
                from robot_pick.kin.urdf_model import RobotModel

                twin = viz.ArmTwin(RobotModel.from_api(base), base)  # GETs the URDF and the meshes, once
            s = arm.state()
            if q_last is None or float(np.abs(np.asarray(s.q) - q_last).max()) > 2e-4:
                twin.log(s.q, f"z {s.tcp[2, 3] * 100:.1f} cm")
                q_last = np.asarray(s.q, float).copy()
            rr.log("plots/jaw/gap_mm", rr.Scalars(float(s.gripper) * S["max_open_mm"]))
            rr.log("plots/force/cap_pct", rr.Scalars(float(S["cap"])))
            n += 1
            if n % 20 == 0 and S["t0"] and S["phase"] != "done":
                _status_doc()  # the elapsed time ticks on
            tp = S["telemetry"]
            if n % 5 == 0 and tp is not None and tp.is_file():
                ld = _tail_load(tp)
                if math.isfinite(ld):
                    rr.log("plots/force/load_pct", rr.Scalars(ld))
            back = period
        except Exception:
            back = min(2.0, back * 2)  # the API or the viewer is away: try again, slower
        time.sleep(max(0.01, back - (time.monotonic() - t)))
