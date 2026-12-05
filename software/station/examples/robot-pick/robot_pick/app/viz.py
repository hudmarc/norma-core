"""Rerun helpers. Everything is logged in the BASE frame under "world/"."""
from __future__ import annotations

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
