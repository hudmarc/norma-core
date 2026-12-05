"""Hand-eye solve on synthetic views with a known camera mount and board pose; each view sees only
part of the ChArUco board, as the gripper cameras do on the real A4 sheet."""
import math

import cv2
import numpy as np
import pytest

from robot_pick.kin.urdf_model import make_T, rot_rpy
from robot_pick.perception import hand_eye as he
from robot_pick.perception.hand_eye import board_points, capture_poses, detect, solve

K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
W, H = 1920, 1080
SQUARE = he.SQUARE_MM
# camera 4 cm up the approach axis (-Y of tcp), 3 cm off to the side, looking roughly along +Y
T_TOOL_CAM = make_T(rot_rpy(-math.pi / 2, 0, 0) @ rot_rpy(0.05, -0.04, 0.03), [0.03, -0.04, 0.01])
# A4 board on the table, its origin corner front-right of the work area, turned 8 deg
T_BASE_BOARD = make_T(rot_rpy(0, 0, math.radians(8)), [0.03, -0.12, 0.0])


def _views(noise_px=0.0, seed=0, yaw=0.0):
    """Per pose: the corners that land inside the image (a partial view), with their ids."""
    rng = np.random.default_rng(seed)
    obj = board_points(SQUARE)
    samples = []
    for _, T_bt in capture_poses((0.13, 0.0), 0.07, yaw):
        T_cb = np.linalg.inv(T_bt @ T_TOOL_CAM) @ T_BASE_BOARD
        z = (T_cb @ np.c_[obj, np.ones(len(obj))].T)[2]
        px, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, None)
        px = px.reshape(-1, 2)
        inside = (z > 0) & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H)
        ids = np.flatnonzero(inside)
        if len(ids) < he.MIN_CORNERS:
            continue
        samples.append((T_bt, ids, px[ids] + rng.normal(0, noise_px, (len(ids), 2))))
    return samples


def test_views_are_partial():
    s = _views()
    assert len(s) >= 10
    assert max(len(ids) for _, ids, _ in s) < len(board_points(SQUARE))  # never the whole board


def test_recovers_mount_exactly_without_noise():
    res = solve(_views(), K, SQUARE)
    assert res["views"] >= 10
    assert np.allclose(np.array(res["T_tool_cam"]), T_TOOL_CAM, atol=1e-4)
    assert np.allclose(np.array(res["T_base_board"]), T_BASE_BOARD, atol=1e-4)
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


def _board_image(px_per_square=60):
    return he.board().generateImage((12 * px_per_square, 17 * px_per_square), marginSize=0, borderBits=1)


def test_detects_a_cropped_turned_patch_of_the_board():
    crop = _board_image()[200:700, 100:600]  # a 500 px patch
    M = cv2.getRotationMatrix2D((250, 250), 20, 1.0)
    crop = cv2.warpAffine(crop, M, (500, 500), borderValue=255)
    found = detect(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
    assert found is not None
    ids, c = found
    assert 10 <= len(ids) < 176
    # every corner found is where the board says it is (through the crop and the turn)
    pts = board_points(SQUARE, ids)[:, :2] / (SQUARE / 1000) * 60 - [100, 200]
    expect = (M @ np.c_[pts, np.ones(len(pts))].T).T
    assert np.abs(expect - c).max() < 1.5


def test_too_little_board_is_rejected():
    assert detect(cv2.cvtColor(_board_image()[:130, :250], cv2.COLOR_GRAY2BGR)) is None


def test_board_pdf_is_written(tmp_path):
    p = he.write_board(tmp_path / "b.pdf")
    assert p.read_bytes()[:5] == b"%PDF-"
    assert np.all(np.array(he.SQUARES) * he.SQUARE_MM < [200, 270])  # fits A4 with the 100 mm line
