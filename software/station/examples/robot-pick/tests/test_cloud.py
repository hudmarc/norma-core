import numpy as np

from robot_pick.perception.cloud import depth_to_points, transform, voxel_downsample


def test_depth_to_points_pinhole():
    K = np.array([[100.0, 0, 2], [0, 100.0, 2], [0, 0, 1]])
    d = np.full((5, 5), 0.5)
    d[0, 0] = np.nan
    pts, _ = depth_to_points(d, K, stride=1)
    assert len(pts) == 24
    centre = pts[np.argmin(np.abs(pts[:, 0]) + np.abs(pts[:, 1]))]
    assert np.allclose(centre, [0, 0, 0.5])
    assert np.isclose(pts[:, 0].max(), 2 * 0.5 / 100)  # u = 4 -> x = (4-2) z / fx


def test_voxel_and_transform():
    pts = np.array([[0.0, 0, 0], [0.001, 0, 0], [0.01, 0, 0]])
    out, _ = voxel_downsample(pts, None, 0.005)
    assert len(out) == 2
    T = np.eye(4)
    T[:3, 3] = [1, 2, 3]
    assert np.allclose(transform(pts, T)[0], [1, 2, 3])
