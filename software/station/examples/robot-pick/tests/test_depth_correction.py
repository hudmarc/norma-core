"""The optional depth correction (perception/depth_correction.py): fitted to board views whose true
depth solvePnP gives, it must undo a smooth disparity error across the image (a warped table)."""
import math

import cv2
import numpy as np
import pytest

from robot_pick.perception import depth_correction as dc
from robot_pick.perception.hand_eye import BoardSpec

SIZE = (1920, 1080)
K = np.array([[757.7, 0, 960], [0, 757.7, 540], [0, 0, 1]])  # the 7v4 robot's rectified K
FXB = K[0, 0] * 0.0697
TRUE_SCALE = 0.97


def warp(u, v):
    """A bowl-and-tilt disparity error (px): edges read nearer than the centre, left nearer than right."""
    x, y = (np.asarray(u) - 960) / 960, (np.asarray(v) - 540) / 540
    return 9.0 * x ** 2 + 6.0 * y ** 2 - 4.0 * x + 2.5 * x * y ** 2 + 1.5


def measured(u, v, d_true):
    return (d_true - warp(u, v)) / TRUE_SCALE


def views(n=12, seed=0, region=None):
    """Board-like views: a patch of corners on a tilted plane 12-30 cm away, somewhere in the image."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        u0, v0 = (rng.uniform(0, 1400), rng.uniform(0, 700)) if region is None else region
        u, v = np.meshgrid(np.linspace(u0, u0 + 500, 8), np.linspace(v0, v0 + 350, 5))
        u, v = u.ravel(), v.ravel()
        z = rng.uniform(0.12, 0.30) + 0.03 * (u - 960) / 960 * rng.uniform(-1, 1) + 0.02 * (v - 540) / 540
        d_true = FXB / z
        d_meas = measured(u, v, d_true) + rng.normal(0, 0.2, len(u))
        out.append({"u": u, "v": v, "d_meas": d_meas, "d_true": d_true, "z_true": z, "size": SIZE,
                    "fx_baseline": FXB, "meta": {}})
    return out


def test_the_fit_undoes_a_known_warp_and_scale():
    corr, rep = dc.fit(views(), "stereo-1", "crestereo:240x320")
    assert rep["without_correction"]["median_abs_mm"] > 2 and rep["without_correction"]["p90_abs_mm"] > 4
    assert rep["with_correction"]["median_abs_mm"] < 0.3
    assert rep["with_correction_held_out"]["median_abs_mm"] < 0.5
    assert abs(corr.scale - TRUE_SCALE) < 0.01
    u, v = np.array([300.0, 960, 1600]), np.array([200.0, 540, 900])
    d_true = FXB / np.array([0.15, 0.2, 0.25])
    z = np.array([0.15, 0.2, 0.25])
    assert np.all(np.abs(FXB / corr.at(u, v, measured(u, v, d_true)) - z) < 0.001)  # within 1 mm
    assert np.abs(FXB / measured(u, v, d_true) - z).max() > 0.004  # raw: ~5 mm off in the middle


def test_too_few_views_are_refused():
    with pytest.raises(ValueError, match="at least"):
        dc.fit(views(n=3), "s", "m")


def test_outside_the_views_the_correction_stays_within_what_they_saw():
    corr, _ = dc.fit(views(region=(700, 350)), "s", "m")  # every view in the middle of the image
    lo, hi = corr.p_range
    f = corr.field()
    assert f.shape == (SIZE[1], SIZE[0]) and lo - 1e-6 <= f.min() and f.max() <= hi + 1e-6


def test_unusable_disparity_stays_unusable_and_the_size_must_match():
    corr = dc.DepthCorrection(1.0, np.zeros(10), (4, 3), 3, (5.0, 5.0), "s", "m")
    disp = np.array([[0.0, 0.2, 10.0, np.nan]] * 3)
    out = corr.apply(disp)
    assert out[0, 0] == 0.0 and out[0, 1] == 0.2 and out[0, 2] == 15.0 and np.isnan(out[0, 3])
    with pytest.raises(ValueError, match="fitted at 4x3"):
        corr.apply(np.zeros((5, 5)))


def test_saved_correction_is_used_only_with_its_own_stereo_calibration_and_depth_net(tmp_path, monkeypatch):
    path = tmp_path / "depth_correction.npz"
    monkeypatch.setattr(dc, "correction_file", lambda: path)
    depth_cfg = {"model": "crestereo", "size": "240x320"}
    assert dc.load_for(depth_cfg, "stereo-1", SIZE) == (None, None)  # no file: raw depth, nothing to say
    corr, _ = dc.fit(views(), "stereo-1", dc.model_id(depth_cfg))
    corr.save()
    got, note = dc.load_for(depth_cfg, "stereo-1", SIZE)
    assert note is None and np.allclose(got.coeffs, corr.coeffs) and got.scale == pytest.approx(corr.scale)
    assert got.meta["views"] == 12
    assert dc.load_for(depth_cfg, "stereo-2", SIZE)[1].startswith("depth correction ignored: fitted with another stereo")
    assert "depth net" in dc.load_for({**depth_cfg, "size": "360x640"}, "stereo-1", SIZE)[1]
    assert "1280x720" in dc.load_for(depth_cfg, "stereo-1", (1280, 720))[1]
    assert dc.load_for({**depth_cfg, "correction": False}, "stereo-1", SIZE) == (None, None)


def test_samples_round_trip_and_coverage(tmp_path):
    for k, s in enumerate(views(n=2)):
        dc.save_sample(s, k, np.zeros((4, 4, 3), np.uint8), {"model": "m", "stereo_id": "s"}, tmp_path)
    back = dc.load_samples(tmp_path)
    assert [s["name"] for s in back] == ["00", "01"] and back[0]["meta"]["model"] == "m"
    assert np.allclose(back[1]["d_true"], views(n=2)[1]["d_true"])
    assert (tmp_path / "00_L.jpg").is_file()
    cells = dc.coverage(back, SIZE)
    assert cells.shape == (dc.GRID[1], dc.GRID[0]) and cells.sum() == 80


def test_corner_samples_read_the_true_disparity_of_a_rendered_board(tmp_path):
    """A board 22 cm away, turned: solvePnP's depth at each corner against a disparity map that has
    the warp in it. Measured minus true must come out as the warp."""
    from robot_pick.perception.stereo_calib import write_board

    spec = BoardSpec((9, 6), 28.0, 21.0)
    board = cv2.imread(str(write_board(spec, tmp_path / "b.png", dpi=150, margin_mm=28.0)), cv2.IMREAD_GRAYSCALE)
    px = int(round(28.0 / 25.4 * 150))
    s = 0.028 / px
    R_b = cv2.Rodrigues(np.array([0.25, -0.15, 0.1]))[0]
    t_b = np.array([-0.12, -0.08, 0.22])
    Hm = K @ np.c_[R_b[:, 0], R_b[:, 1], t_b] @ np.array([[s, 0, -px * s], [0, s, -px * s], [0, 0, 1]])
    L = cv2.cvtColor(cv2.warpPerspective(board, Hm, SIZE, flags=cv2.INTER_AREA, borderValue=128), cv2.COLOR_GRAY2BGR)
    v, u = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    n = R_b[:, 2]
    z = (n @ t_b) / (rays @ n)  # camera-z depth of the board plane at every pixel
    disp = (FXB / z - warp(u, v)).astype(np.float32)
    got = dc.corner_samples(L, disp, K, 0.0697, spec)
    assert got is not None and len(got["u"]) > 30
    assert 0.20 < got["board_distance_m"] < 0.32  # its corner is 22 cm away; it is tilted away from the camera
    assert np.allclose(got["d_true"] - got["d_meas"], warp(got["u"], got["v"]), atol=0.6)


def test_stereo_depth_applies_the_correction_and_keeps_the_raw_disparity():
    from types import SimpleNamespace

    from robot_pick.perception.stereo_depth import StereoDepth

    sd = StereoDepth.__new__(StereoDepth)
    sd.rect = SimpleNamespace(rectify=lambda a, b: (a, b), K=np.array([[100.0, 0, 2], [0, 100.0, 1], [0, 0, 1]]),
                              baseline_m=0.1)
    sd.model = SimpleNamespace(disparity=lambda L, R: np.full((3, 80), 20.0))
    sd.timings, sd.last_raw_disp = {}, None
    sd.correction = dc.DepthCorrection(1.0, np.zeros(10), (80, 3), 3, (5.0, 5.0), "s", "m")
    img = np.zeros((3, 80, 3), np.uint8)
    _, depth, _ = sd.compute(img, img)
    assert np.allclose(sd.last_raw_disp, 20.0)
    assert depth[1, 60] == pytest.approx(100.0 * 0.1 / 25.0)  # 20 px + 5 px of correction
    sd.correction = None
    _, depth, _ = sd.compute(img, img)
    assert depth[1, 60] == pytest.approx(100.0 * 0.1 / 20.0)
    assert math.isnan(depth[1, 10])  # the left strip the right camera cannot see stays empty
