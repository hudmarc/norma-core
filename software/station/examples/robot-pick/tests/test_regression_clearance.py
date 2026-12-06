"""Regression (bug 4, motion-safety review 2026-12-06): SafeArm's table clearance must cover the robot's bodies,
not only link origins and the tool point.

SafeArm._path_clearance samples the straight joint path and takes the lowest of the tcp and the moving link
ORIGINS. The gripper housing and jaws extend centimetres beyond those points, so a goal can pass the check while
the gripper is inside the table. The case below was found offline (random search with this model) and is checked
here independently: link origins and tcp stay >= min_clearance along the whole path, every other SafeArm rule
passes, and the collision meshes (hardware/elrobot/simulation/assets, the arm API's collision geometry) reach
~17 mm below the table at the goal.

Offline: FakeArm-style stub, the URDF file in tests/, STL files from the repo. No arm API, no station.
"""
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from robot_pick import load_config
from robot_pick.arm.driver import Plan
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.urdf_model import RobotModel

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
ASSETS = REPO / "hardware" / "elrobot" / "simulation" / "assets"
MODEL = RobotModel.from_file(HERE / "elrobot_model.urdf")
CFG = load_config()
# Bodies at a fixed height by design (on the table in every pose), as SafeArm itself skips them.
FIXED = ("base_link", "table_surface", "Joint_01_1", "ST3215_1_v1_1", "ST3215_2_v1_1")

Q_START = np.zeros(8)  # stretched forward, tool ~22 cm above the table
Q_GOAL = np.radians([0.0, 14.2, 91.3, -56.1, 70.0, -65.4, 40.8, 53.0])  # wrist tilted, tool 21 mm above the table


class StubArm:
    simulated = True


def _stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.unique(np.frombuffer(data, rec, n, 84)["v"].reshape(-1, 3).astype(float), axis=0)


def _mesh_lowest(q) -> tuple[float, str]:
    """Lowest collision-mesh vertex (BASE z, m) of the moving links at q."""
    poses = MODEL.fk_all(q)
    best = (math.inf, "")
    for v in MODEL.visuals:
        if v.link in FIXED:
            continue
        T = poses[v.link] @ v.T_origin
        z = float((_stl_vertices(ASSETS / v.mesh) * np.array(v.scale) @ T[2, :3] + T[2, 3]).min())
        best = min(best, (z, v.link))
    return best


def _origins_lowest_on_path(q0, q1, n=60) -> float:
    """Lowest tcp / moving-link origin along the straight joint path: what SafeArm's rule covers today."""
    lo = math.inf
    for a in np.linspace(0, 1, n):
        for link, T in MODEL.fk_all(q0 + a * (q1 - q0)).items():
            if link not in FIXED:
                lo = min(lo, T[2, 3])
    return lo


def _plan() -> Plan:
    return Plan(MODEL.tcp(Q_GOAL), Q_START.copy(), Q_GOAL.copy(), None, True, "", {})


def test_the_case_passes_every_rule_except_true_body_clearance():
    """Ground truth for the xfail below (not xfail itself): only body clearance should block this move."""
    s = CFG["safety"]
    tcp = MODEL.tcp(Q_GOAL)[:3, 3]
    box = s["workspace_box"]
    assert all(lo <= v <= hi for v, (lo, hi) in zip(tcp, (box["x"], box["y"], box["z"])))
    lim = MODEL.limits()
    margin = math.radians(s["joint_margin_deg"])
    assert np.all(Q_GOAL[:7] > lim[:, 0] + margin) and np.all(Q_GOAL[:7] < lim[:, 1] - margin)
    assert np.degrees(np.abs(Q_GOAL[:7] - Q_START[:7])).max() < s["max_joint_delta_deg"]
    assert _origins_lowest_on_path(Q_START, Q_GOAL) >= s["min_clearance_m"]  # origins and tcp: clear
    z, link = _mesh_lowest(Q_GOAL)
    assert z < -0.010 and link.startswith("Gripper")  # the gripper housing is >1 cm inside the table


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="bug 4: SafeArm._path_clearance checks only link origins and the tcp (24 samples), not the "
                          "jaw/gripper meshes: this goal puts the gripper ~17 mm into the table and passes")
def test_safearm_blocks_a_goal_whose_gripper_mesh_is_inside_the_table():
    check = SafeArm(StubArm(), MODEL, CFG, out=lambda *_: None, work_area=None).check(_plan())
    assert not check.ok
