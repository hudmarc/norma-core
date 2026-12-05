"""Localization on a ray-cast scene: table plane z = 0, a red 3 cm cube, the gripper jaws hanging into
view; camera posed like the real one (gripper down at the view pose, hand-eye mount)."""
import math

import numpy as np
import pytest

from robot_pick.arm.driver import down
from robot_pick.kin.urdf_model import make_T, rot_rpy
from robot_pick.perception.detect import Box2D
from robot_pick.perception.objects import localize, merge_views, project, should_be_visible, table_footprint

W, H = 960, 540
K = np.array([[379.0, 0, 480], [0, 379.0, 270], [0, 0, 1]])  # the real rectified K at half size
# camera in the tool frame like the calibrated one: up the approach axis, off to the side, looking down
T_TOOL_CAM = make_T(rot_rpy(-math.pi / 2, 0, 0) @ rot_rpy(-0.47, 0, 0), [-0.035, -0.057, 0.064])
TOOL = down(0.12, 0.0, 0.08, -1.47)
T_BC = TOOL @ T_TOOL_CAM
CUBE = (np.array([0.13, 0.02, 0.0]), np.array([0.03, 0.03, 0.03]))  # min corner, size


def _aabb_hit(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (lo - o) / d, (hi - o) / d
    tmin = np.nanmax(np.minimum(t0, t1), axis=-1)
    tmax = np.nanmin(np.maximum(t0, t1), axis=-1)
    return np.where((tmax >= tmin) & (tmax > 0), np.maximum(tmin, 0), np.inf)


BASELINE = 0.0697
T_BC_RIGHT = T_BC @ make_T(np.eye(3), [BASELINE, 0, 0])  # rectified right camera: +baseline along x


def render(cube=CUBE, jaws=True, T=T_BC):
    """Depth along the camera z (m) and a BGR image: grey table, red cube, dark jaws."""
    v, u = np.mgrid[0:H, 0:W]
    rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    R, o = T[:3, :3], T[:3, 3]
    d = rays_c @ R.T
    t_table = np.where(d[..., 2] < 0, -o[2] / d[..., 2], np.inf)
    lo, size = cube
    t_cube = _aabb_hit(o, d, lo, lo + size)
    t = np.minimum(t_table, t_cube)
    img = np.full((H, W, 3), 150, np.uint8)
    img[t_cube <= t_table] = (30, 30, 200)  # BGR red
    if jaws:  # a slab 1-4 cm under the camera in the image's lower right: the jaws
        jaw = (u > 0.7 * W) & (v > 0.75 * H)
        t = np.where(jaw, np.minimum(t, 0.04), t)
        img[jaw] = (20, 20, 20)
    return t, img  # t is the ray length with z_cam = 1, i.e. the camera-z depth


def _box_of(cube=CUBE, pad=8, T=T_BC):
    lo, size = cube
    corners = np.array([[x, y, z] for x in (lo[0], lo[0] + size[0]) for y in (lo[1], lo[1] + size[1])
                        for z in (lo[2], lo[2] + size[2])])
    px = np.array([project(c, T, K)[0] for c in corners])
    return (*(px.min(0) - pad), *(px.max(0) + pad))


def test_scene_is_in_view():
    (u, v), d = project(CUBE[0] + CUBE[1] / 2, T_BC, K)
    assert 0 < u < W and 0 < v < H and d > 0


def test_cube_is_located_to_millimetres():
    depth, img = render()
    o = localize(Box2D("cube", 0.9, _box_of()), img, depth, K, T_BC, max_z=TOOL[2, 3] - 0.01)
    assert o is not None
    centre = CUBE[0][:2] + CUBE[1][:2] / 2
    assert np.linalg.norm(o.centroid[:2] - centre) < 0.0025
    assert abs(o.top_z - 0.03) < 0.002
    assert 0.025 < o.size[0] < 0.04 and abs(o.size[2] - 0.03) < 0.002
    assert o.colour == "red"
    hover = o.hover(0.02)
    assert abs(hover[2] - 0.05) < 0.002


def test_jaws_and_table_are_not_the_object():
    depth, img = render(cube=(np.array([0.5, 0.5, 0.0]), np.array([0.01, 0.01, 0.01])))  # cube out of view
    whole = (0.0, 0.0, float(W), float(H))
    assert localize(Box2D("thing", 0.5, whole), img, depth, K, T_BC, max_z=TOOL[2, 3] - 0.01) is None


def test_visibility_and_occlusion():
    depth, _ = render()
    top_centre = CUBE[0] + CUBE[1] * np.array([0.5, 0.5, 1.0])
    assert should_be_visible(top_centre, T_BC, K, depth)
    assert not should_be_visible(np.array([0.6, 0.4, 0.0]), T_BC, K, depth)  # out of view
    behind = CUBE[0] + CUBE[1] * np.array([0.5, 0.5, 0.0])  # under the cube: hidden by it from the camera?
    (u, v), d = project(behind, T_BC, K)
    if 0 <= u < W and 0 <= v < H:
        assert not should_be_visible(behind, T_BC, K, depth)


def test_footprint_surrounds_the_point_under_the_jaws():
    fp = table_footprint(T_BC, K, (H, W))
    assert np.all(np.isfinite(fp))
    from matplotlib.path import Path

    assert Path(fp).contains_point(TOOL[:2, 3])


@pytest.mark.parametrize("shift", [(-0.03, 0.0), (0.02, -0.03), (0.0, 0.04)])
def test_located_anywhere_in_view(shift):
    cube = (CUBE[0] + np.array([*shift, 0.0]), CUBE[1])
    depth, img = render(cube)
    o = localize(Box2D("cube", 0.9, _box_of(cube)), img, depth, K, T_BC, max_z=TOOL[2, 3] - 0.01)
    assert o is not None
    assert np.linalg.norm(o.centroid[:2] - (cube[0][:2] + cube[1][:2] / 2)) < 0.0035


def test_footprint_long_axis_and_size():
    from robot_pick.perception.objects import footprint

    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.03, -0.01], [0.03, 0.01], (4000, 2))  # 6 x 2 cm
    a = math.radians(30)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    length, width, ang = footprint(pts @ R.T + [0.12, 0.03])
    assert abs(length - 0.06) < 0.004 and abs(width - 0.02) < 0.002
    assert abs(math.remainder(ang - a, math.pi)) < math.radians(2)


@pytest.mark.parametrize("shift", [(0.0, 0.0), (-0.03, 0.0), (0.02, -0.03)])
def test_right_camera_box_locates_the_same_object(shift):
    """A box found in the right image, localized through the left depth map, lands on the same cube."""
    cube = (CUBE[0] + np.array([*shift, 0.0]), CUBE[1])
    depth, img = render(cube)
    box_r = _box_of(cube, T=T_BC_RIGHT)
    box_l = _box_of(cube)
    assert abs(box_r[0] - box_l[0]) > 20  # the views really differ: the cube sits elsewhere in the right image
    o = localize(Box2D("cube", 0.8, box_r), img, depth, K, T_BC, max_z=TOOL[2, 3] - 0.01, camera="R",
                 baseline_m=BASELINE)
    assert o is not None and o.cameras == "R"
    centre = cube[0][:2] + cube[1][:2] / 2
    assert np.linalg.norm(o.centroid[:2] - centre) < 0.0035
    assert abs(o.top_z - 0.03) < 0.002 and o.colour == "red"
    # the left image's box, read as if it came from the right camera, is in the wrong place
    wrong = localize(Box2D("cube", 0.8, box_l), img, depth, K, T_BC, max_z=TOOL[2, 3] - 0.01, camera="R",
                     baseline_m=BASELINE)
    assert wrong is None or np.linalg.norm(wrong.centroid[:2] - centre) > 0.01 or wrong.n_points < o.n_points / 2


def test_both_cameras_merge_into_one_object():
    depth, img = render()
    kw = dict(max_z=TOOL[2, 3] - 0.01, baseline_m=BASELINE)
    left = localize(Box2D("cube", 0.6, _box_of()), img, depth, K, T_BC, camera="L", **kw)
    right = localize(Box2D("cube", 0.9, _box_of(T=T_BC_RIGHT)), img, depth, K, T_BC, camera="R", **kw)
    other = localize(Box2D("cube", 0.5, _box_of()), img, depth, K, T_BC, camera="L", **kw)
    other = type(other)(**{**other.__dict__, "label": "ball",  # another thing 2.5 cm away: not merged
                           "centroid": other.centroid + [0.025, 0, 0]})
    merged, where = merge_views([left, right, other])
    assert len(merged) == 2 and where == [0, 0, 1]
    assert merged[0].cameras == "LR" and merged[0].score == 0.9
    assert merged[1].cameras == "L"


def test_right_only_object_is_kept():
    """Seen only by the right camera (the left one's detector missed it): still an object."""
    depth, img = render()
    right = localize(Box2D("cube", 0.7, _box_of(T=T_BC_RIGHT)), img, depth, K, T_BC, max_z=TOOL[2, 3] - 0.01,
                     camera="R", baseline_m=BASELINE)
    merged, where = merge_views([right])
    assert len(merged) == 1 and where == [0] and merged[0].cameras == "R"


def test_ball_and_red_ball_merge_but_other_colours_do_not():
    from dataclasses import replace

    depth, img = render()
    kw = dict(max_z=TOOL[2, 3] - 0.01, baseline_m=BASELINE)
    left = localize(Box2D("red cube", 0.9, _box_of()), img, depth, K, T_BC, camera="L", **kw)
    right = localize(Box2D("cube", 0.5, _box_of(T=T_BC_RIGHT)), img, depth, K, T_BC, camera="R", **kw)
    merged, where = merge_views([left, right])
    assert len(merged) == 1 and merged[0].label == "red cube" and merged[0].cameras == "LR"
    merged, _ = merge_views([left, replace(right, colour="blue")])
    assert len(merged) == 2


def test_one_thing_two_names_is_one_object_named_as_asked():
    """Left camera says 'toy', right says 'ball', same spot: one object, called what the operator asked for."""
    from dataclasses import replace

    depth, img = render()
    kw = dict(max_z=TOOL[2, 3] - 0.01, baseline_m=BASELINE)
    left = localize(Box2D("toy", 0.33, _box_of()), img, depth, K, T_BC, camera="L", **kw)
    right = localize(Box2D("ball", 0.13, _box_of(T=T_BC_RIGHT)), img, depth, K, T_BC, camera="R", **kw)
    merged, where = merge_views([left, right], prefer=["ball", "strawberry", "toy"])
    assert len(merged) == 1 and merged[0].label == "ball" and merged[0].cameras == "LR" and merged[0].score == 0.33
    merged, _ = merge_views([left, right])  # no preference: the better-scored name
    assert merged[0].label == "toy"
    far = replace(right, centroid=right.centroid + [0.02, 0, 0])  # 2 cm apart, different names: two things
    assert len(merge_views([left, far])[0]) == 2
