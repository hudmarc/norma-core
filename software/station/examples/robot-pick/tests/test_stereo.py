"""Stereo calibration + rectification + depth math on synthetic images with known geometry."""
import cv2
import numpy as np
import pytest

from robot_pick.perception import stereo_calib as sc
from robot_pick.perception.depth import depth_from_disparity

W, H = 1280, 720
K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
BASELINE = 0.06
TOE_IN_DEG = 4.0
SQUARE_MM = 25.0


def _right_pose():
    """Right camera: 6 cm to the right of the left one, turned 4 deg inwards (about Y)."""
    R = cv2.Rodrigues(np.array([0.0, -np.radians(TOE_IN_DEG), 0.0]))[0]
    C = np.array([BASELINE, 0.0, 0.0])  # right camera centre in the left frame
    return R, -R @ C  # X_r = R X_l + T


def _render(board, px, margin, R_cam, T_cam, R_b, t_b, rng):
    """Image of a textured plane carrying the checkerboard, seen by camera (R_cam, T_cam)."""
    s = SQUARE_MM / 1000.0 / px
    ox = oy = margin + px  # first inner corner, board pixels
    S = np.array([[s, 0, -ox * s], [0, s, -oy * s], [0, 0, 1]])
    Rw = R_cam @ R_b
    tw = R_cam @ t_b + T_cam
    Hm = K @ np.c_[Rw[:, 0], Rw[:, 1], tw] @ S
    tex = cv2.GaussianBlur(rng.integers(60, 200, board.shape, dtype=np.uint8), (3, 3), 0)
    tex[margin // 2: -margin // 2, margin // 2: -margin // 2] = board[margin // 2: -margin // 2, margin // 2: -margin // 2]
    img = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=128)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    d = tmp_path_factory.mktemp("pairs")
    board_path = sc.write_board(d / "board.png", SQUARE_MM, dpi=150)
    board = cv2.imread(str(board_path), cv2.IMREAD_GRAYSCALE)
    px = int(round(SQUARE_MM / 25.4 * 150))
    rng = np.random.default_rng(1)
    Rr, Tr = _right_pose()
    n = 0
    for i in range(40):
        if n == 14:
            break
        R_b = cv2.Rodrigues(rng.uniform(-0.35, 0.35, 3))[0]
        t_b = np.array([rng.uniform(-0.12, 0.02), rng.uniform(-0.08, 0.0), rng.uniform(0.35, 0.55)])
        L = _render(board, px, px, np.eye(3), np.zeros(3), R_b, t_b, rng)
        Rimg = _render(board, px, px, Rr, Tr, R_b, t_b, rng)
        if sc.find_corners(L) is None or sc.find_corners(Rimg) is None:
            continue
        cv2.imwrite(str(d / f"{n:02d}_L.png"), L)
        cv2.imwrite(str(d / f"{n:02d}_R.png"), Rimg)
        n += 1
    assert n >= 10, f"only {n} usable synthetic pairs"
    out = d / "stereo.npz"
    res = sc.solve(SQUARE_MM, pairs_dir=d, out=out)
    return res, out


def test_solve_recovers_geometry(synthetic):
    res, _ = synthetic
    print(res)
    assert res["rms_px"]["stereo"] < 0.5
    assert abs(res["baseline_mm"] - BASELINE * 1000) < 1.0
    assert abs(res["angle_between_cameras_deg"] - TOE_IN_DEG) < 0.3
    assert res["epipolar_row_error_px"]["mean"] < 0.3
    assert not res["left_right_swapped"]


def test_rectifier_baseline_and_depth(synthetic):
    _, out = synthetic
    rect = sc.Rectifier.load(out)
    assert abs(rect.baseline_m - BASELINE) < 0.001
    # a point 0.40 m in front of the rectified left camera has disparity fx * B / Z
    fx = rect.K[0, 0]
    disp = np.full((4, 400), fx * rect.baseline_m / 0.40)
    z = depth_from_disparity(disp, fx, rect.baseline_m)
    matched = np.arange(400) - disp[0] >= 8  # columns whose match lies inside the right image
    assert np.allclose(z[:, matched], 0.40)
    assert np.isnan(z[:, ~matched]).all()


def test_left_strip_without_a_match_is_invalid():
    """Up close the left camera sees a strip the right one does not: no depth there, not an invented one."""
    disp = np.full((2, 1000), 500.0)
    z = depth_from_disparity(disp, 758.0, 0.07)
    assert np.isnan(z[:, :508]).all() and np.isfinite(z[:, 508:]).all()


def test_swapped_cameras_detected(synthetic, tmp_path):
    """Feed the pairs with left/right exchanged: solve must notice and swap back."""
    import shutil

    _, out = synthetic
    src = out.parent
    for f in src.glob("*_L.png"):
        shutil.copy(f, tmp_path / f.name.replace("_L", "_R"))
        shutil.copy(str(f).replace("_L.png", "_R.png"), tmp_path / f.name)
    res = sc.solve(SQUARE_MM, pairs_dir=tmp_path, out=tmp_path / "s.npz")
    assert res["left_right_swapped"]
    assert abs(res["baseline_mm"] - BASELINE * 1000) < 1.0


@pytest.mark.skipif(not (sc.ROOT / "models/crestereo/crestereo_combined_iter5_240x320.onnx").is_file(),
                    reason="CREStereo weights not downloaded")
@pytest.mark.parametrize("dist", [0.30, 0.45])
def test_end_to_end_depth_on_synthetic_pair(synthetic, dist):
    """Render a board at a known distance, rectify, run CREStereo, compare with the true geometry."""
    from robot_pick.perception.depth import CREStereo
    from robot_pick.perception.stereo_depth import board_depth_error

    _, out = synthetic
    rect = sc.Rectifier.load(out)
    board = cv2.imread(str(out.parent / "board.png"), cv2.IMREAD_GRAYSCALE)
    px = int(round(SQUARE_MM / 25.4 * 150))
    rng = np.random.default_rng(7)
    R_b = cv2.Rodrigues(np.array([0.15, -0.1, 0.05]))[0]
    t_b = np.array([-0.10, -0.06, dist])
    Rr, Tr = _right_pose()
    a = _render(board, px, px, np.eye(3), np.zeros(3), R_b, t_b, rng)
    b = _render(board, px, px, Rr, Tr, R_b, t_b, rng)
    L, R = rect.rectify(a, b)
    disp = CREStereo("240x320").disparity(L, R)
    depth = depth_from_disparity(disp, rect.K[0, 0], rect.baseline_m)
    res = board_depth_error(L, depth, rect.K, SQUARE_MM)
    print(dist, res)
    assert res is not None and res["corners"] > 40
    assert abs(res["median_err_mm"]) < 15  # plan: < 15 mm after filtering


def test_debug_views_depth_colours_and_anaglyph_channels():
    from robot_pick.perception.views import anaglyph, depth_colour

    d = np.full((100, 200), np.nan)
    d[:, :100] = 0.10  # near half
    d[:, 100:180] = 0.30  # far half; the last 20 columns have no depth
    img = depth_colour(d)
    near, far, none = img[50, 50], img[50, 150], img[50, 190]
    assert near[2] > near[0] and far[0] > far[2]  # near is red, far is blue (BGR)
    assert not none.any()  # no depth: black
    L = np.zeros((10, 10, 3), np.uint8); L[:, :5] = 255
    R = np.zeros((10, 10, 3), np.uint8); R[:, 5:] = 255
    a = anaglyph(L, R)
    assert tuple(a[0, 0]) == (255, 0, 0) and tuple(a[0, 9]) == (0, 0, 255)  # left blue, right red
