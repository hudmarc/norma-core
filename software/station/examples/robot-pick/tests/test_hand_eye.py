"""Hand-eye solve on synthetic views with a known camera mount and board pose."""
import math

import cv2
import numpy as np
import pytest

from robot_pick.kin.urdf_model import make_T, rot_rpy
from robot_pick.perception.hand_eye import board_points, capture_poses, solve

K = np.array([[758.0, 0, 960], [0, 758.0, 540], [0, 0, 1]])
SQUARE = 25.0
# camera 12 cm behind the tool point along the approach axis (-Y of tcp), 3 cm off, looking along +Y
T_TOOL_CAM = make_T(rot_rpy(-math.pi / 2, 0, 0) @ rot_rpy(0.05, -0.04, 0.03), [0.03, -0.12, 0.01])
T_BASE_BOARD = make_T(rot_rpy(0, 0, math.radians(8)), [0.07, -0.08, 0.0])


def _views(noise_px=0.0, seed=0, yaw=0.0):
    rng = np.random.default_rng(seed)
    obj = board_points(SQUARE)
    samples = []
    for _, T_bt in capture_poses((0.13, 0.0), 0.07, yaw):
        T_cb = np.linalg.inv(T_bt @ T_TOOL_CAM) @ T_BASE_BOARD
        if np.any((T_cb @ np.c_[obj, np.ones(len(obj))].T)[2] <= 0):
            continue
        px, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, None)
        samples.append((T_bt, px.reshape(-1, 2) + rng.normal(0, noise_px, (len(obj), 2))))
    return samples


def test_recovers_mount_exactly_without_noise():
    res = solve(_views(), K, SQUARE)
    assert res["views"] >= 10
    assert np.allclose(np.array(res["T_tool_cam"]), T_TOOL_CAM, atol=1e-4)
    assert res["spread_mm"] < 0.05 and abs(res["board_height_mm"]) < 0.1


def test_with_half_pixel_noise_errors_stay_millimetric():
    res = solve(_views(noise_px=0.5, seed=1), K, SQUARE)
    err_mm = np.linalg.norm(np.array(res["T_tool_cam"])[:3, 3] - T_TOOL_CAM[:3, 3]) * 1000
    print(res["spread_mm"], err_mm, res["reprojection_px"])
    assert err_mm < 3.0
    assert res["spread_mm"] < 2.0 and abs(res["board_height_mm"]) < 2.0


def test_too_few_views_is_an_error():
    with pytest.raises(ValueError):
        solve(_views()[:3], K, SQUARE)


def test_yaw_keeps_the_approach_down_and_turns_only_the_jaws():
    yaw = math.radians(-84.5)
    poses = dict(capture_poses((0.13, 0.0), 0.07, yaw))
    R = poses["centre"][:3, :3]
    assert np.allclose(R[:, 1], [0, 0, -1], atol=1e-9)  # approach axis (tcp +Y) straight down
    assert math.isclose(math.atan2(R[1, 0], R[0, 0]), yaw, abs_tol=1e-9)
    assert np.allclose(poses["left"][:3, 3], [0.13, 0.03, 0.07])  # shifts stay along BASE axes


def test_recovers_mount_at_a_turned_yaw():
    res = solve(_views(yaw=math.radians(-84.5)), K, SQUARE)
    assert np.allclose(np.array(res["T_tool_cam"]), T_TOOL_CAM, atol=1e-4)
