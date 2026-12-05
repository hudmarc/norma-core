"""Hand-eye calibration with the team's ChArUco board (9x6 squares of 28 mm, DICT_5X5_100):
synthetic views with a known camera mount and board pose, each seeing only part of the board as
the gripper cameras do, plus detection on rendered images of the board in both marker layouts."""
import math

import cv2
import numpy as np
import pytest

from robot_pick import load_config
from robot_pick.kin.urdf_model import make_T, rot_rpy
from robot_pick.perception import hand_eye as he
from robot_pick.perception.hand_eye import BoardSpec, board_points, capture_poses, detect, solve

SPEC = BoardSpec((9, 6), 28.0, 21.0, "DICT_5X5_100", None)
K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
W, H = 1920, 1080
# camera 4 cm up the approach axis (-Y of tcp), 3 cm off to the side, looking roughly along +Y
T_TOOL_CAM = make_T(rot_rpy(-math.pi / 2, 0, 0) @ rot_rpy(0.05, -0.04, 0.03), [0.03, -0.04, 0.01])
# the 25 x 17 cm board on the table under the work area, turned 8 deg
T_BASE_BOARD = make_T(rot_rpy(0, 0, math.radians(8)), [0.03, -0.10, 0.0])


def test_config_describes_the_team_board():
    assert BoardSpec.from_config(load_config()) == SPEC


def test_board_points_match_opencv():
    for legacy in (False, True):
        b = SPEC.board(legacy=legacy)
        assert np.allclose(board_points(SPEC.squares, SPEC.square_mm), np.asarray(b.getChessboardCorners()))
    assert len(board_points(SPEC.squares, SPEC.square_mm)) == 8 * 5


def _views(noise_px=0.0, seed=0, yaw=0.0):
    """Per pose: the corners that land inside the image (a partial view), with their ids."""
    rng = np.random.default_rng(seed)
    obj = board_points(SPEC.squares, SPEC.square_mm)
    samples = []
    for _, T_bt in capture_poses((0.13, 0.0), 0.07, yaw):
        T_cb = np.linalg.inv(T_bt @ T_TOOL_CAM) @ T_BASE_BOARD
        z = (T_cb @ np.c_[obj, np.ones(len(obj))].T)[2]
        px, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, None)
        px = px.reshape(-1, 2)
        ids = np.flatnonzero((z > 0) & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H))
        if len(ids) < he.MIN_CORNERS:
            continue
        samples.append((T_bt, ids, px[ids] + rng.normal(0, noise_px, (len(ids), 2)), SPEC.squares, False))
    return samples


def test_views_are_partial():
    s = _views()
    assert len(s) >= 10
    assert max(len(ids) for _, ids, *_ in s) < 40  # never the whole board


def test_recovers_mount_exactly_without_noise():
    res = solve(_views(), K, SPEC.square_mm)
    assert res["views"] >= 10
    assert np.allclose(np.array(res["T_tool_cam"]), T_TOOL_CAM, atol=1e-4)
    assert np.allclose(np.array(res["T_base_board"]), T_BASE_BOARD, atol=1e-4)
    assert res["spread_mm"] < 0.05 and abs(res["board_height_mm"]) < 0.1


def test_with_half_pixel_noise_errors_stay_millimetric():
    res = solve(_views(noise_px=0.5, seed=1), K, SPEC.square_mm)
    err_mm = np.linalg.norm(np.array(res["T_tool_cam"])[:3, 3] - T_TOOL_CAM[:3, 3]) * 1000
    print(res["views"], res["corners"], res["spread_mm"], err_mm, res["reprojection_px"])
    assert err_mm < 3.0
    assert res["spread_mm"] < 2.0 and abs(res["board_height_mm"]) < 2.0


def test_recovers_mount_at_a_turned_yaw():
    res = solve(_views(yaw=math.radians(-84.5)), K, SPEC.square_mm)
    assert np.allclose(np.array(res["T_tool_cam"]), T_TOOL_CAM, atol=1e-4)


def test_too_few_views_is_an_error():
    with pytest.raises(ValueError):
        solve(_views()[:3], K, SPEC.square_mm)


def test_mixed_board_orientations_are_an_error():
    s = _views()
    s[0] = (*s[0][:3], (6, 9), False)
    with pytest.raises(ValueError):
        solve(s, K, SPEC.square_mm)


def test_views_read_with_the_other_layout_mix_in():
    """Every other view labelled as a legacy reading does (one column lower); solve shifts them back."""
    dx, dy = he.legacy_shift(SPEC.squares, SPEC.dictionary)
    assert (dx, dy) == (1, 0)
    cols = SPEC.squares[0] - 1
    mixed = []
    for i, (T_bt, ids, px, sq, _) in enumerate(_views()):
        if i % 2:
            keep = ids % cols >= dx  # the first column has no legacy label
            ids, px = ids[keep] - dx, px[keep]
        mixed.append((T_bt, ids, px, sq, bool(i % 2)))
    res = solve(mixed, K, SPEC.square_mm)
    assert np.allclose(np.array(res["T_tool_cam"]), T_TOOL_CAM, atol=1e-4)
    assert res["spread_mm"] < 0.05


def test_yaw_keeps_the_approach_down_and_turns_only_the_jaws():
    yaw = math.radians(-84.5)
    poses = dict(capture_poses((0.13, 0.0), 0.07, yaw))
    R = poses["centre"][:3, :3]
    assert np.allclose(R[:, 1], [0, 0, -1], atol=1e-9)  # approach axis (tcp +Y) straight down
    assert math.isclose(math.atan2(R[1, 0], R[0, 0]), yaw, abs_tol=1e-9)
    assert np.allclose(poses["left"][:3, 3], [0.13, 0.03, 0.07])  # shifts stay along BASE axes


# -- detection on rendered images of the board --------------------------------------------------

PX = 100  # px per square in the renders


def _render(legacy: bool, marker_mm: float = 21.0):
    spec = BoardSpec(SPEC.squares, SPEC.square_mm, marker_mm, SPEC.dictionary, legacy)
    return spec.board(legacy=legacy).generateImage((9 * PX, 6 * PX), marginSize=0, borderBits=1)


def _patch(img, angle=15):
    """A 600 x 400 px patch (part of the board), turned `angle` deg. Returns it and the px transform."""
    M = cv2.getRotationMatrix2D((300, 200), angle, 1.0)
    crop = cv2.warpAffine(img[100:500, 150:750], M, (600, 400), borderValue=255)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), M


def _corner_error(found, M):
    pts = board_points(found.squares, SPEC.square_mm, found.ids)[:, :2] / (SPEC.square_mm / 1000) * PX - [150, 100]
    return np.abs((M @ np.c_[pts, np.ones(len(pts))].T).T - found.corners).max()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("marker_mm", [21.0, 18.0])  # the config's 21 mm also reads an 18 mm-marker print
def test_auto_layout_finds_the_right_corners(legacy, marker_mm):
    img, M = _patch(_render(legacy, marker_mm))
    found = detect(img, SPEC)
    assert found is not None and found.squares == (9, 6)
    assert len(found.ids) >= he.MIN_CORNERS
    pts = board_points(found.squares, SPEC.square_mm, found.ids, found.legacy)[:, :2] / (SPEC.square_mm / 1000) * PX
    pts -= np.array(he.legacy_shift(SPEC.squares, SPEC.dictionary)) * PX * legacy  # legacy board: frame is 1 square over
    expect = (M @ np.c_[pts - [150, 100], np.ones(len(pts))].T).T
    assert np.abs(expect - found.corners).max() < 1.0


@pytest.mark.parametrize("true_legacy", [False, True])
def test_both_readings_land_in_the_same_frame(true_legacy):
    """Whichever layout a view is read with, board_points puts its corners in one frame."""
    img, _ = _patch(_render(true_legacy))
    pos = {}
    for lg in (False, True):
        f = detect(img, BoardSpec(SPEC.squares, SPEC.square_mm, SPEC.marker_mm, SPEC.dictionary, lg))
        assert f is not None
        P = board_points(f.squares, SPEC.square_mm, f.ids, f.legacy)
        for c, p in zip(f.corners, P):
            pos.setdefault(tuple(np.round(c).astype(int)), []).append(p)
    pairs = [v for v in pos.values() if len(v) == 2]
    assert len(pairs) >= 6
    assert max(np.linalg.norm(a - b) for a, b in pairs) < 1e-9


def test_board_turned_90_deg_on_the_table_still_reads():
    img = cv2.rotate(_render(False), cv2.ROTATE_90_CLOCKWISE)
    found = detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), SPEC)
    assert found is not None and len(found.ids) == 40


def test_too_little_board_is_rejected():
    img = _render(False)
    assert detect(cv2.cvtColor(img[:150, :250], cv2.COLOR_GRAY2BGR), SPEC) is None
