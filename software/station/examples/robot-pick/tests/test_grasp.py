"""Top-down grasp planning: jaw turn, height, opening, holding check."""
import math

import numpy as np

from robot_pick import load_config
from robot_pick.perception.objects import ObjectObs
from robot_pick.planning.grasp import SAG_M, combine_looks, grasp_yaw, holding, nearest_equivalent, plan_grasp

CFG = load_config()["grasp"]
REF = math.radians(-84)


def obj(length=0.05, width=0.02, height=0.03, axis=0.0, table=0.0, xy=(0.13, -0.01), n=800, top=None):
    top = table + height if top is None else top
    return ObjectObs("clay", 0.8, (0, 0, 1, 1), np.array([*xy, top - height / 2]), top,
                     (length, width, height), axis, (0, 200, 150), "red", n, table_z=table)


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
    assert math.isclose(p.open_frac, max(CFG["min_open_frac"], (0.02 + CFG["open_margin_m"]) / 0.05))
    flat = plan_grasp(obj(height=0.016), REF, CFG)
    assert flat.z_grasp == CFG["min_tip_z_m"]  # half of 1.6 cm would put the tips at 0.8 cm


SAGGY = {**CFG, "sag_m": 0.010}  # the 2026-12-05 measurement: real tips 8.8-10.8 mm under the FK tool point


def test_without_sag_m_the_floor_is_fk_only():
    """Default (no grasp.sag_m): unchanged; a 3 cm object's 1.5 cm grasp puts the real tips ~0.5 cm up."""
    assert SAG_M == 0.0
    p = plan_grasp(obj(height=0.03), REF, {k: v for k, v in CFG.items() if k != "sag_m"})
    assert math.isclose(p.z_grasp - 0.0108, 0.0042, abs_tol=1e-9)


def test_with_sag_m_the_floor_is_for_the_real_tips():
    p = plan_grasp(obj(height=0.03), REF, SAGGY)
    assert p.ok
    assert math.isclose(p.z_grasp, CFG["min_tip_z_m"] + 0.010)  # FK 2.2 cm: real tips ~1.2 cm up
    assert 0.03 - (p.z_grasp - 0.010) >= 0.004  # and still 8 mm into the object
    tall = plan_grasp(obj(height=0.05), REF, SAGGY)
    assert math.isclose(tall.z_grasp, 0.05 - CFG["depth_m"])  # tall objects: the usual 1.5 cm depth (FK)


def test_with_sag_m_an_object_the_real_tips_cannot_reach_into_is_refused_not_missed():
    """The 1.17 cm-high strawberry (test below): with a real-tip floor of 1.2 cm the jaws would close above
    it. The plan says so instead of reporting ok."""
    p = plan_grasp(obj(height=0.0117), REF, SAGGY)
    assert not p.ok and "below its top" in p.reason
    assert plan_grasp(obj(height=0.0117), REF, {**SAGGY, "min_tip_z_m": 0.006}).ok  # a 6 mm real floor reaches it


def test_too_wide_or_too_flat_is_refused():
    assert not plan_grasp(obj(length=0.08, width=0.06), REF, CFG).ok
    assert not plan_grasp(obj(height=0.004), REF, CFG).ok


def test_holding():
    assert holding(0.4, CFG) == (True, 20.0)
    assert not holding(0.02, CFG)[0]


def test_jaws_open_wide_and_hover_high_even_for_a_tiny_estimate():
    """A close look sized a 3.5 cm strawberry 2 mm wide with its top 0.7 cm up: the plan must still
    open the jaws wide and hover above where a real object could be, not land the tips on it."""
    p = plan_grasp(obj(length=0.002, width=0.001, height=0.007), REF, CFG)
    assert p.open_frac * CFG["max_open_mm"] >= 40
    assert p.z_hover >= CFG["min_hover_z_m"] > 0.007 + CFG["hover_m"]


def test_a_broken_close_look_is_ignored():
    """The real numbers (objects.db, 2026-12-05 23:16): first look 3.5 x 2.5 cm, top 1.2 cm, 5510 points;
    the close look from straight above: 2.4 x 0.8 mm, top -0.9 cm, 391 points."""
    first = obj(length=0.035, width=0.025, height=0.015, xy=(0.1268, 0.0764), n=5510, top=0.0117, table=-0.0034)
    close = obj(length=0.0024, width=0.0008, height=0.006, xy=(0.1178, 0.0622), n=391, top=-0.0088, table=-0.015)
    o, note = combine_looks(first, close)
    assert o is first and "unreliable" in note
    assert plan_grasp(o, REF, CFG).ok


def test_a_good_close_look_moves_the_grasp_but_never_lowers_it():
    first = obj(length=0.035, width=0.025, height=0.025, xy=(0.13, 0.0), n=5000, top=0.025)
    close = obj(length=0.030, width=0.022, height=0.012, xy=(0.135, 0.004), n=8000, top=0.012)
    o, _ = combine_looks(first, close)
    assert np.allclose(o.centroid[:2], (0.135, 0.004))  # where: from the close look
    assert o.top_z == 0.025 and o.size[:2] == (0.035, 0.025)  # how high and wide: never below the first look
    assert combine_looks(first, None)[0] is first
