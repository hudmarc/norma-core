"""Second-opinion clearance (kin/clearance.py) and its SafeArm hook: offline, fake arm, no API."""
import math
from pathlib import Path

import numpy as np
import pytest

from robot_pick import load_config
from robot_pick.arm.driver import Plan, down
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.clearance import ToolClearance, servo_path, straight_path
from robot_pick.kin.urdf_model import RobotModel

MODEL = RobotModel.from_file(Path(__file__).with_name("elrobot_model.urdf"))
CFG = load_config()
TC = ToolClearance.from_config(MODEL, CFG)

# Placo FK of the arm API (elrobot-ik, 2026-12-06): q -> tcp position, tcp approach axis (+Y), jaw 01 origin.
GOLDEN = [
    ([0.0187, 0.2099, 0.042, 1.6558, 0.9907, 0.4078, -1.4993, 1.2215], [-0.057707, -0.052265, -0.039607], [-0.490514, -0.325273, -0.808451], [-0.007909, -0.157779, 0.402001]),
    ([-0.1007, 0.3549, 1.516, -0.8911, -0.803, -0.1489, -1.5973, 0.771], [0.222219, -0.038034, -0.097636], [0.614766, -0.180717, -0.767726], [-0.077613, 0.283242, 0.038906]),
    ([1.3531, -0.3938, 0.9673, -1.611, -0.8663, 0.8298, -0.5173, 1.9602], [-0.042615, 0.2167, 0.346289], [-0.380743, 0.858543, 0.343421], [0.171024, 0.051987, -0.015433]),
    ([-0.2013, 0.3984, 0.3007, 0.3476, 1.2302, 0.2287, -2.0519, 0.1519], [0.206067, -0.078325, -0.069083], [0.38874, -0.29619, -0.872441], [-0.203683, -0.089619, 0.150296]),
    ([-0.7691, -1.3053, -1.3626, -0.7694, 0.8593, -0.2992, 1.4151, 2.1266], [-0.262261, 0.299186, -0.010723], [-0.487305, 0.753404, -0.441493], [0.108774, 0.049476, -0.060544]),
    ([-0.5216, -0.8503, 0.6615, 0.2548, 1.8988, 0.5606, -1.5425, 2.007], [0.150981, -0.182165, 0.204506], [0.499671, -0.858413, 0.116002], [-0.27055, -0.022306, 0.212123]),
]
# Clear at both ends (every moving body >= 5 cm up), the open jaw 01 under the table in between.
DIP_A = np.array([-0.601, 0.6787, 0.5576, -1.0417, -0.3286, -0.0441, 0.5962, 0.0])
DIP_B = np.array([-0.7295, 0.0072, 0.9881, -0.4493, -1.685, 1.3775, 0.6792, 0.0])
# Tool point 7.9 cm up, the camera pair 0.2 cm above the table (gripper turned over).
CAMERA_LOW = np.array([0.6411, -0.9412, 1.1512, 0.1308, -0.7741, -0.0446, -2.73, 0.0])
# Gripper vertical at the grasp floor (tool point 1.2 cm), from the arm API's IK.
GRASP = np.radians([18.6, 5.9, 1.4, 12.4, 1.6, 70.6, -13.3, 0.0])


def test_numpy_fk_matches_the_arm_api_fk_to_a_micrometre():
    for q, tcp, axis, jaw in GOLDEN:
        P = MODEL.fk_all(q)
        assert np.allclose(P["tcp"][:3, 3], tcp, atol=1e-5)
        assert np.allclose(P["tcp"][:3, 1], axis, atol=1e-5)
        assert np.allclose(P["Gripper_Jaw_01_v1_1"][:3, 3], jaw, atol=1e-5)


def test_meshes_and_cameras_are_loaded_from_the_repo():
    assert TC is not None and TC.camera is not None
    assert {"Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"} <= set(TC.verts)
    assert "base_link" not in TC.verts  # fixed-height bodies are not checked


def test_jaw_link_origins_are_nowhere_near_the_jaws():
    """Why origins cannot stand in for the jaws: the URDF puts the jaw joints ~0.3 m from the jaw meshes."""
    P = MODEL.fk_all(GRASP)
    h = TC.heights(GRASP)
    assert P["tcp"][2, 3] == pytest.approx(0.012, abs=0.002)
    assert h["Gripper_Jaw_01_v1_1"] == pytest.approx(0.0125, abs=0.002)  # the real jaw: at the tool point
    assert P["Gripper_Jaw_01_v1_1"][2, 3] > 0.25  # its link origin: 30+ cm up


def test_servo_path_is_not_the_straight_line():
    q0, q1 = np.zeros(8), np.array([0.6, -0.1, 0.3, 0, 0, 0, 0, 0])
    s, p = straight_path(q0, q1), servo_path(q0, q1)
    assert np.allclose(s[-1], q1) and np.allclose(p[-1], q1)
    k = np.flatnonzero(np.isclose(p[:, 1], -0.1))[0]
    assert p[k, 0] == pytest.approx(0.1)  # joint 2 has arrived when joint 1 has done a sixth of its move


def test_regression_middle_of_the_move_dips_while_both_ends_are_clear():
    assert min(TC.heights(DIP_A).values()) > 0.05 and min(TC.heights(DIP_B).values()) > 0.05
    r = TC.move(DIP_A, DIP_B, 0.01)
    assert r.problems and r.lowest == "Gripper_Jaw_01_v1_1" and r.min_clearance_m < 0.0


def test_camera_low_while_the_tool_point_is_high_is_caught():
    assert MODEL.tcp(CAMERA_LOW)[2, 3] > 0.07
    r = TC.move(np.zeros(8), CAMERA_LOW, 0.01)  # arriving there (a start already low is exempt)
    assert any(p.startswith("cameras") for p in r.problems)


def test_a_start_on_the_table_may_lift_but_not_sink():
    low = GRASP.copy()
    low[1] += math.radians(4)  # lean forward: the jaws dip to ~0.3 cm
    assert 0.0 < TC.heights(low)["Gripper_Jaw_01_v1_1"] < 0.01
    up = GRASP.copy()
    up[1] -= math.radians(10)
    assert not TC.move(low, up, 0.01).problems
    deeper = low.copy()
    deeper[1] += math.radians(1)
    assert TC.move(low, deeper, 0.01).problems


class _FakeArm:
    simulated = True

    def __init__(self, q_start, q_goal):
        self.q_start, self.q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)

    def plan(self, T, gripper=None):
        return Plan(T, self.q_start.copy(), self.q_goal.copy(), gripper, True, "", {})


def test_safearm_hook_blocks_a_move_whose_middle_dips():
    safe = SafeArm(_FakeArm(DIP_A, DIP_B), MODEL, CFG, out=lambda *_: None, work_area=None)
    assert safe.tool_clearance is not None
    c = safe.check(safe.arm.plan(down(0.16, 0.0, 0.06)))
    assert not c.ok and any("Gripper_Jaw_01_v1_1" in p and "servo path" in p for p in c.problems)
    assert c.lowest_link == "Gripper_Jaw_01_v1_1" and c.min_clearance_m < 0


def test_safearm_hook_passes_the_grasp_descent():
    """hover (4.5 cm) -> grasp floor (1.2 cm), gripper vertical: jaws stay >= 1 cm, nothing blocks."""
    hover = np.radians([18.7, 4.9, -5.5, 7.5, 1.7, 83.4, -13.1, 0.0])
    safe = SafeArm(_FakeArm(hover, GRASP), MODEL, CFG, out=lambda *_: None, work_area=None)
    c = safe.check(safe.arm.plan(down(0.16, 0.05, 0.012)))
    assert c.ok, c.problems
