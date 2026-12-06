"""Rerun helpers. Everything is logged in the BASE frame under "world/"."""
from __future__ import annotations

import math
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import rerun as rr


VIEWER_PORT = 9876


def _viewer_running(port: int = VIEWER_PORT) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    except OSError:
        return False


def init(app_id: str, *, spawn: bool, save: str | None) -> None:
    rr.init(app_id)
    if save:
        rr.save(save)
    elif spawn:
        # Reuse an open viewer, else start the one bundled in rerun-sdk ourselves, detached and with
        # its output discarded (rr.spawn() needs `rerun` on PATH, and the viewer kept our stdout open).
        if not _viewer_running():
            viewer = Path(rr.__file__).resolve().parent.parent / "rerun_cli" / "rerun"
            subprocess.Popen([str(viewer) if viewer.is_file() else "rerun", "--port", str(VIEWER_PORT)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
            for _ in range(150):
                if _viewer_running():
                    break
                time.sleep(0.1)
        rr.connect_grpc(f"rerun+http://127.0.0.1:{VIEWER_PORT}/proxy")
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    try:  # the demo layout (blueprint), status panel and plots: app/viz_demo.py; never fatal
        from robot_pick.app import viz_demo

        viz_demo.enable()
    except Exception:
        pass


def hello() -> int:
    """A base-frame axis triad, a table-sized point grid and the arm's rough reach: returns points logged."""
    rr.log("world/base", rr.Arrows3D(origins=[[0, 0, 0]] * 3, vectors=np.eye(3) * 0.1,
                                     colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                                     labels=["X fwd", "Y left", "Z up"]))
    xs, ys = np.meshgrid(np.linspace(0.0, 0.35, 36), np.linspace(-0.25, 0.25, 51))
    table = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    rr.log("world/table", rr.Points3D(table, colors=[180, 180, 180], radii=0.002))
    a = np.linspace(-np.pi / 2, np.pi / 2, 60)
    reach = np.c_[0.20 * np.cos(a), 0.20 * np.sin(a), np.full_like(a, 0.05)]
    rr.log("world/reach_0.20m", rr.LineStrips3D([reach], colors=[255, 160, 0]))
    return len(table)


class ArmTwin:
    """The arm's STL meshes in Rerun, posed by our FK from joint angles (BASE frame)."""

    def __init__(self, model, api_base: str = "http://127.0.0.1:8020", entity: str = "world/arm"):
        import urllib.request

        self.model, self.entity = model, entity
        cache: dict[str, bytes] = {}
        for i, v in enumerate(model.visuals):
            if v.mesh not in cache:
                with urllib.request.urlopen(f"{api_base}/urdf/assets/{v.mesh}", timeout=10) as f:
                    cache[v.mesh] = f.read()
            rr.log(f"{entity}/{i}_{v.link}", rr.Asset3D(contents=cache[v.mesh], media_type="model/stl",
                                                        albedo_factor=[200, 200, 210, 255]), static=True)

    def log(self, q8, tcp_label: str = "tcp") -> None:
        poses = self.model.fk_all(q8)
        for i, v in enumerate(self.model.visuals):
            T = poses[v.link] @ v.T_origin
            rr.log(f"{self.entity}/{i}_{v.link}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3], scale=v.scale))
        T = poses["tcp"]
        rr.log("world/tcp", rr.Arrows3D(origins=[T[:3, 3]] * 3, vectors=(T[:3, :3] * 0.04).T,
                                        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]))
        rr.log("world/tcp_point", rr.Points3D([T[:3, 3]], radii=0.004, labels=[tcp_label]))


# -- work area and motion paths ------------------------------------------------------------------

PATH_COLOURS = {  # status -> RGB
    "planned": [80, 160, 255], "waiting_for_go": [255, 200, 0], "moving": [0, 220, 255],
    "reached": [0, 200, 80], "blocked": [255, 60, 60], "motor_fault": [255, 0, 200],
}
PATH_OTHER = [255, 140, 0]  # stalled, held, cancelled, timeout...


def work_area_lines(center, radius: float, n_rings: int = 6, n_meridians: int = 12, n: int = 72,
                    z_min: float = 0.0) -> list[np.ndarray]:
    """Wireframe of the sphere's part above z_min (the table): latitude rings and meridians."""
    cx, cy, cz = center
    strips = []
    for k in range(n_rings + 1):  # rings from the table (or the equator) up to near the top
        lo = math.asin(max(-1.0, min(1.0, (z_min - cz) / radius)))
        phi = lo + (math.pi / 2 - lo) * k / (n_rings + 1)
        z, rr_ = cz + radius * math.sin(phi), radius * math.cos(phi)
        a = np.linspace(0, 2 * math.pi, n)
        strips.append(np.c_[cx + rr_ * np.cos(a), cy + rr_ * np.sin(a), np.full(n, z)])
    for m in range(n_meridians):
        a = 2 * math.pi * m / n_meridians
        phi = np.linspace(-math.pi / 2, math.pi / 2, n // 2)
        pts = np.c_[cx + radius * np.cos(phi) * math.cos(a), cy + radius * np.cos(phi) * math.sin(a),
                    cz + radius * np.sin(phi)]
        strips.append(pts[pts[:, 2] >= z_min])
    return [s for s in strips if len(s) >= 2]


def log_work_area(work_area) -> None:
    """The work-area sphere (station.yaml work-area) as a wireframe above the table, at world/work_area."""
    if work_area is None:
        rr.log("world/work_area", rr.Clear(recursive=True), static=True)
        return
    strips = work_area_lines(work_area.center_m, work_area.radius_m)
    rr.log("world/work_area", rr.LineStrips3D(strips, colors=[120, 200, 255, 90], radii=0.0006), static=True)
    rr.log("world/work_area/label", rr.Points3D(
        [[work_area.center_m[0], work_area.center_m[1], work_area.center_m[2] + work_area.radius_m]],
        radii=0.003, colors=[120, 200, 255], labels=[f"work area r={work_area.radius_m * 100:.0f} cm"]), static=True)


def log_motion(current: dict | None, recent: list[dict] = ()) -> None:
    """The current planned path (tool point, BASE) at world/motion/current, its target and goal pose, and
    the earlier ones dimmed at world/motion/recent. Takes the path dicts of SafeArm / GET /motion/path."""
    if current is None:
        rr.log("world/motion", rr.Clear(recursive=True))
        return
    col = PATH_COLOURS.get(current["status"], PATH_OTHER)
    pts = np.asarray(current["tcp_path_m"], float)
    rr.log("world/motion/current", rr.LineStrips3D([pts], colors=[col], radii=0.002,
                                                   labels=[f"#{current['id']} {current['label'] or 'move'}: {current['status']}"]))
    rr.log("world/motion/current/waypoints", rr.Points3D(pts, colors=[col], radii=0.0025))
    rr.log("world/motion/target", rr.Points3D([current["target"]["position_m"]], colors=[col], radii=0.006,
                                              labels=["target"]))
    old = [np.asarray(p["tcp_path_m"], float) for p in recent if p["id"] != current["id"] and len(p["tcp_path_m"]) >= 2]
    if old:
        rr.log("world/motion/recent", rr.LineStrips3D(old, colors=[[160, 160, 160, 120]] * len(old), radii=0.001))
    else:
        rr.log("world/motion/recent", rr.Clear(recursive=False))
