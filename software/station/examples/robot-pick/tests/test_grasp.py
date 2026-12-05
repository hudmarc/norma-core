"""Top-down grasp planning: jaw turn, height, opening, holding check."""
import math

import numpy as np

from robot_pick import load_config
from robot_pick.perception.objects import ObjectObs
from robot_pick.planning.grasp import grasp_yaw, holding, nearest_equivalent, plan_grasp

CFG = load_config()["grasp"]
REF = math.radians(-84)


def obj(length=0.05, width=0.02, height=0.03, axis=0.0, table=0.0):
    return ObjectObs("clay", 0.8, (0, 0, 1, 1), np.array([0.13, -0.01, table + height / 2]), table + height,
                     (length, width, height), axis, (0, 200, 150), "red", 800, table_z=table)


def test_equivalent_yaw_is_the_nearest_half_turn():
    assert math.isclose(nearest_equivalent(math.radians(100), REF), math.radians(-80))
    assert math.isclose(nearest_equivalent(math.radians(-80), REF), math.radians(-80))


def test_jaws_close_across_the_narrow_side():
    # long axis along x (0 deg): jaws must close along y, i.e. yaw = +-90 deg; nearest to -84 is -90
    y = grasp_yaw(0.0, 0.05, 0.02, REF)
    assert math.isclose(y, math.radians(-90), abs_tol=1e-9)
    # long axis at 45 deg: close along 135 deg == -45 deg
    assert math.isclose(grasp_yaw(math.radians(45), 0.05, 0.02, REF), math.radians(-45), abs_tol=1e-9)


def test_round_objects_keep_the_current_yaw():
    assert grasp_yaw(1.0, 0.03, 0.028, REF) == REF


def test_grasp_heights_and_opening():
    p = plan_grasp(obj(), REF, CFG)
    assert p.ok
    assert math.isclose(p.z_hover, 0.03 + CFG["hover_m"])
    assert math.isclose(p.z_grasp, 0.03 - CFG["depth_m"])  # 1.5 cm into a 3 cm object
    assert math.isclose(p.open_frac, (0.02 + CFG["open_margin_m"]) / 0.05)
    flat = plan_grasp(obj(height=0.016), REF, CFG)
    assert flat.z_grasp == CFG["min_tip_z_m"]  # half of 1.6 cm would put the tips at 0.8 cm


def test_too_wide_or_too_flat_is_refused():
    assert not plan_grasp(obj(length=0.08, width=0.06), REF, CFG).ok
    assert not plan_grasp(obj(height=0.004), REF, CFG).ok


def test_holding():
    assert holding(0.4, CFG) == (True, 20.0)
    assert not holding(0.02, CFG)[0]
