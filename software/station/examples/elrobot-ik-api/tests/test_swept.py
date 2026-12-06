"""Swept-path clearance, dense interpolation and continuous IK (offline: no station, no hardware)."""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from elrobot_ik.kinematics import swept
from elrobot_ik.kinematics.model import TCP_FRAME
from elrobot_ik.kinematics.transforms import make_transform, rpy_to_rotation

READY = [*np.radians([0, -30, 30, 0, 0, 0, 0]), 0.0]
# Two clear configurations (every moving body >= 5 cm above the table, no self-contact) whose straight
# joint path puts the OPEN jaw 01 under the table half-way (found by a seeded random search).
DIP_A = [-0.601, 0.6787, 0.5576, -1.0417, -0.3286, -0.0441, 0.5962, 0.0]
DIP_B = [-0.7295, 0.0072, 0.9881, -0.4493, -1.685, 1.3775, 0.6792, 0.0]
# Open gripper with the tool point 5.2 cm up while jaw 01 is at 2.9 cm (tilted about the approach axis).
OPEN_JAW_LOW = [-1.3178, 1.4093, -1.2151, -0.3146, 0.8347, 1.2445, -2.169, 0.0]
# Tool point 7.9 cm up while the camera pair is 0.2 cm above the table (gripper turned over).
CAMERA_LOW = [0.6411, -0.9412, 1.1512, 0.1308, -0.7741, -0.0446, -2.73, 0.0]


def down(x, y, z, yaw=-1.47):
    return make_transform(rpy_to_rotation(-math.pi / 2, 0.0, yaw), (x, y, z))


@pytest.fixture(scope="module")
def q_view(model, solver):
    """robot-pick's view pose, solved for joint-limit margin (the nearest one from READY has joint 6 at
    98 deg, which SafeArm refuses: within 5 deg of its 101 deg limit)."""
    r = solver.solve_pose(down(0.12, 0.0, 0.08), READY, accept=lambda q: not model.collisions(q).any)
    assert r.accepted
    assert model.joint_limits[5].upper - r.angles[5] >= math.radians(5)
    return np.array(r.angles)


def test_self_check_is_relative_to_the_start_so_validate_the_lift_before_the_descent(model, q_view):
    """Joint_05/06 touch from q6 = 99.7 deg. Leaving that contact passes; entering it does not."""
    touching = q_view.copy()
    touching[5] = math.radians(100.5)
    assert any(frozenset(p) == {"Joint_05_v1_1", "Joint_06_v1_1"} for p in model.collisions(list(touching)).self_pairs)
    leave = swept.path_clearance(model, [touching, q_view])
    enter = swept.path_clearance(model, [q_view, touching])
    assert not leave.self_pairs
    assert enter.self_pairs == [("Joint_05_v1_1", "Joint_06_v1_1")] or enter.self_pairs == [("Joint_06_v1_1", "Joint_05_v1_1")]


# -- an oracle that does not use swept.py: its own STL reading, finer sampling, an unpruned placo model --


def _oracle_vertices(model):
    out = {}
    for link in ET.parse(model.urdf_path).getroot().findall("link"):
        col = link.find("collision")
        mesh = None if col is None else col.find("geometry/mesh")
        if mesh is None:
            continue
        data = Path(mesh.get("filename")).read_bytes()
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        v = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].reshape(-1, 3)
        xyz = np.array([float(s) for s in col.find("origin").get("xyz").split()])
        out[link.get("name")] = v.astype(float) * 0.001 + xyz  # every collision origin rpy is 0 in this URDF
    return out


@pytest.fixture(scope="module")
def oracle(model):
    import placo

    from elrobot_ik.kinematics.model import _quiet_stdout

    verts = _oracle_vertices(model)
    fresh = _quiet_stdout(lambda: placo.RobotWrapper(str(model.urdf_path)))

    def heights(q):
        model.set_angles(q)
        h = {n: float((V @ model.frame_urdf(n)[2, :3]).min() + model.frame_urdf(n)[2, 3])
             for n, V in verts.items() if n not in swept.FIXED_HEIGHT_LINKS}
        T = model.frame_urdf(TCP_FRAME)
        for b in swept.DEFAULT_CAMERA_BOXES:
            h[b.name] = float((b.corners() @ T[2, :3]).min() + T[2, 3])
        return h, T[:3, 3].copy()

    def self_pairs(q):
        from tests.test_model import _unpruned_pairs

        return {p for p in _unpruned_pairs(fresh, model, q) if "table_surface" not in p}

    return heights, self_pairs


FINE_STEP = math.radians(0.5)  # the oracle samples twice as densely as the checker


def _fine(q0, q1, step=FINE_STEP):
    return swept.densify(q0, q1, step)


# -- interpolation ---------------------------------------------------------------------------------


def test_densify_includes_both_ends_and_keeps_steps_small():
    q0, q1 = np.zeros(8), np.array([0.5, -0.2, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0])
    d = swept.densify(q0, q1)
    assert np.allclose(d[0], q0) and np.allclose(d[-1], q1)
    assert np.max(np.abs(np.diff(d[:, :7], axis=0))) <= math.radians(1) + 1e-12
    assert len(swept.densify(q0, q0)) == 2


def test_servo_path_moves_every_joint_at_the_same_rate_and_stops_at_its_goal():
    q0 = np.zeros(8)
    q1 = np.array([0.6, -0.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    p = swept.servo_path(q0, q1)
    assert np.allclose(p[0], q0) and np.allclose(p[-1], q1)
    assert np.all(np.diff(p[:, 0]) >= -1e-12) and np.all(np.diff(p[:, 1]) <= 1e-12)
    k = np.flatnonzero(np.isclose(p[:, 1], -0.1))[0]  # joint 2 arrives first, when every joint has turned 0.1
    assert p[k, 0] == pytest.approx(0.1) and p[k, 2] == pytest.approx(0.1)
    assert np.max(np.abs(np.diff(p[:, :7], axis=0))) <= math.radians(1) + 1e-12


def test_gripper_angle_maps_the_api_fraction_like_the_service(model):
    upper = model.joint_limits[7].upper
    assert swept.gripper_angle(model, 1.0) == pytest.approx(0.0)  # open = URDF 0 rad
    assert swept.gripper_angle(model, 0.0) == pytest.approx(upper)  # closed = upper limit
    # and the jaws really are apart at 0 rad: jaw 01 sits 25 mm further along the tool X axis
    model.set_angles([0.0] * 7 + [0.0])
    open_x = (np.linalg.inv(model.frame_urdf(TCP_FRAME)) @ model.frame_urdf("Gripper_Jaw_01_v1_1"))[0, 3]
    model.set_angles([0.0] * 7 + [upper])
    closed_x = (np.linalg.inv(model.frame_urdf(TCP_FRAME)) @ model.frame_urdf("Gripper_Jaw_01_v1_1"))[0, 3]
    assert open_x - closed_x == pytest.approx(0.0115 * upper, abs=0.002)


# -- geometry --------------------------------------------------------------------------------------


def test_tool_point_is_the_closed_jaw_tip_edge_and_open_jaws_do_not_reach_below_it(model, solver):
    """Gripper vertical: the closed tips are 0.4-0.5 mm above the tool point; open, jaw 02 is level with
    it (0.0 mm) and jaw 01 0.9 mm above. Gripper body 47 mm, camera box 39 mm above."""
    for g in (0.0, model.joint_limits[7].upper):
        r = solver.solve_pose(down(0.16, 0.0, 0.06), [0.0] * 7 + [g])
        assert r.reachable
        rep = swept.path_clearance(model, [r.angles], margin_m=0.0, check_self=False)
        z_tcp = model.fk(r.angles)[2, 3]
        assert rep.worst_link.startswith("Gripper_Jaw")
        assert -0.0002 <= rep.min_clearance_m - z_tcp <= 0.001
    box = swept.DEFAULT_CAMERA_BOXES[0]
    assert box.center[1] == pytest.approx(-0.057, abs=0.01)  # 57 mm up the approach axis from the tool point


# -- path_clearance --------------------------------------------------------------------------------


def test_regression_endpoints_clear_but_the_middle_dips_under_the_table(model):
    for q in (DIP_A, DIP_B):
        alone = swept.path_clearance(model, [q], check_self=False)
        assert alone.ok and alone.min_clearance_m > 0.05
    rep = swept.path_clearance(model, [DIP_A, DIP_B])
    assert not rep.ok
    assert rep.min_clearance_m < 0.0 and rep.worst_link == "Gripper_Jaw_01_v1_1"
    assert any("Gripper_Jaw_01_v1_1" in p for p in rep.problems)
    assert len(rep.dense_path) >= 80  # 81.5 deg at <= 1 deg


def test_regression_open_jaw_below_margin_while_the_tool_point_is_above(model):
    assert model.fk(OPEN_JAW_LOW)[2, 3] > 0.05
    rep = swept.path_clearance(model, [OPEN_JAW_LOW], check_self=False)
    assert not rep.ok and rep.worst_link == "Gripper_Jaw_01_v1_1" and rep.min_clearance_m < 0.03
    closed = swept.path_clearance(model, [OPEN_JAW_LOW], gripper=model.joint_limits[7].upper, check_self=False)
    assert closed.min_clearance_m > rep.min_clearance_m + 0.005  # closing pulls the jaw in


def test_regression_camera_below_margin_while_the_tool_point_is_above(model):
    assert model.fk(CAMERA_LOW)[2, 3] > 0.07
    rep = swept.path_clearance(model, [CAMERA_LOW], check_self=False)
    assert not rep.ok and rep.worst_link == "camera:stereo_pair"
    assert swept.path_clearance(model, [CAMERA_LOW], check_self=False, cameras=()).ok


def test_gripper_opening_change_checks_both_extremes(model):
    upper = model.joint_limits[7].upper
    path = [[*OPEN_JAW_LOW[:7], upper], [*OPEN_JAW_LOW[:7], 0.0]]
    rep = swept.path_clearance(model, path, check_self=False, margin_m=0.0)
    assert rep.min_clearance_m == pytest.approx(swept.path_clearance(model, [OPEN_JAW_LOW], check_self=False).min_clearance_m)


def test_sag_margin_adds_to_the_margin(model, q_view):
    base = swept.path_clearance(model, [q_view], check_self=False)
    assert base.ok
    spare = base.min_clearance_m - swept.DEFAULT_MARGIN_M
    assert swept.path_clearance(model, [q_view], check_self=False, sag_margin_m=spare - 0.001).ok
    assert not swept.path_clearance(model, [q_view], check_self=False, sag_margin_m=spare + 0.001).ok


def test_one_degree_sampling_is_within_half_a_millimetre_of_fine_sampling(model, oracle):
    heights, _ = oracle
    rng = np.random.default_rng(4)
    for _ in range(6):
        a = np.array([rng.uniform(l.lower * 0.6, l.upper * 0.6) for l in model.joint_limits[:7]] + [0.0])
        b = np.array([rng.uniform(l.lower * 0.6, l.upper * 0.6) for l in model.joint_limits[:7]] + [0.0])
        rep = swept.path_clearance(model, [a, b], margin_m=-1.0, check_self=False)
        fine = min(min(heights(q)[0].values()) for q in _fine(a, b, math.radians(0.1)))
        assert rep.min_clearance_m - fine < 0.0005


# -- the vertical grasp approach -------------------------------------------------------------------


def test_straight_line_descent_is_vertical_dense_and_passes_only_as_a_low_segment(model, solver, q_view):
    q_above = solver.solve_pose(down(0.16, 0.05, 0.07), q_view, nearest=True).angles
    path = swept.straight_line(solver, down(0.16, 0.05, 0.07), down(0.16, 0.05, 0.015), q_above)
    assert path is not None
    tcp = swept.tcp_world_path(model, path)
    assert np.max(np.linalg.norm(tcp[:, :2] - [0.16, 0.05], axis=1)) < 0.001
    assert tcp[-1, 2] == pytest.approx(0.015, abs=0.001) and np.all(np.diff(tcp[:, 2]) < 0.0005)
    assert np.max(np.abs(np.diff(path[:, :7], axis=0))) <= math.radians(1) + 1e-9
    assert not swept.path_clearance(model, path).ok  # jaws at 1.5 cm < 4 cm
    low = swept.path_clearance(model, path, low_ok_from=0)
    assert low.ok, low.problems
    assert not swept.path_clearance(model, path, low_ok_from=0, sag_margin_m=0.02).ok  # 1.5 cm < 2 cm sag allowance
    lift = swept.path_clearance(model, path[::-1], low_ok_until=len(path) - 1, gripper=model.joint_limits[7].upper,
                                held_object=swept.held_box(0.03, 0.03, 0.03, grip_depth_m=0.015))  # top 3 cm: bottom on the table
    assert lift.ok, lift.problems


def test_low_segment_is_verified_not_trusted(model, solver, q_view):
    """A single-goal descent is not vertical: the joint line drifts ~3 mm, the equal-rate servo path ~27 mm."""
    q_above = solver.solve_pose(down(0.16, 0.05, 0.08), q_view, nearest=True).angles
    q_grasp = solver.solve_pose(down(0.16, 0.05, 0.015), q_above, nearest=True).angles
    servo = swept.servo_path(q_above, q_grasp)
    drift = np.linalg.norm(swept.tcp_world_path(model, servo)[:, :2] - [0.16, 0.05], axis=1)
    assert np.max(drift) > 0.01
    rep = swept.path_clearance(model, servo, low_ok_from=0)
    assert not rep.ok and any("drifts" in p for p in rep.problems)
    # a path that is not a grasp approach at all (DIP) cannot be waived either
    assert not swept.path_clearance(model, [DIP_A, DIP_B], low_ok_from=0).ok


def test_low_segment_keeps_the_full_margin_for_arm_links(model, solver, q_view):
    q_above = solver.solve_pose(down(0.16, 0.05, 0.08), q_view, nearest=True).angles
    path = swept.straight_line(solver, down(0.16, 0.05, 0.08), down(0.16, 0.05, 0.02), q_above)
    rep = swept.path_clearance(model, path, low_ok_from=0, margin_m=0.12, check_self=False)
    assert not rep.ok
    assert all(not p.startswith(("Gripper", "camera", "ST3215_8")) for p in rep.problems), rep.problems


def test_solve_continuous_refuses_a_branch_flip(model, solver, q_view):
    T = model.fk(q_view)
    near = swept.solve_continuous(solver, T, q_view, math.radians(5))
    assert near is not None and np.max(np.abs(np.subtract(near.angles[:7], q_view[:7]))) <= math.radians(5)
    flipped = q_view.copy()
    flipped[4] += math.pi / 2  # a seed on another wrist branch, far from any solution within 5 deg
    assert swept.solve_continuous(solver, T, flipped, math.radians(5)) is None
    assert swept.straight_line(solver, T, down(0.16, 0.05, 0.015), flipped, max_joint_step_rad=math.radians(5)) is None


def test_move_clearance_checks_the_servo_path_too(model):
    rep = swept.move_clearance(model, DIP_A, DIP_B, check_self=False)
    assert not rep.ok
    with pytest.raises(ValueError):
        swept.move_clearance(model, DIP_A, DIP_B, low_ok_from=0)


def test_standard_pick_flow_is_accepted(model, solver, q_view):
    """ready -> view -> above the object -> vertical descent -> lift -> home, as the executor would check it."""
    ok = lambda q: not model.collisions(q).any
    up = model.joint_limits[7].upper
    # ready -> view streamed as dense waypoints passes; sent as ONE goal, the equal-speed servos take
    # another path and the open jaws pass 1.2 cm over the table.
    assert swept.path_clearance(model, swept.densify(READY, q_view)).ok
    single = swept.move_clearance(model, READY, q_view)
    assert not single.ok and single.min_clearance_m < 0.02 and single.worst_link.startswith("Gripper_Jaw")
    q_above = solver.solve_pose(down(0.17, -0.04, 0.07), q_view, accept=ok, nearest=True).angles
    assert swept.move_clearance(model, q_view, q_above).ok
    descent = swept.straight_line(solver, down(0.17, -0.04, 0.07), down(0.17, -0.04, 0.012), q_above)
    assert swept.path_clearance(model, descent, low_ok_from=0).ok
    lift = swept.path_clearance(model, descent[::-1], gripper=up, low_ok_until=len(descent) - 1,
                                held_object=swept.held_box(0.025, 0.025, 0.03, grip_depth_m=0.018))  # 3 cm tall, gripped at 1.2 cm
    assert lift.ok, lift.problems
    q_home = solver.solve_pose(down(0.16, 0.0, 0.06), q_above, accept=ok, nearest=True).angles
    assert swept.move_clearance(model, [*q_above[:7], up], [*q_home[:7], up]).ok


# -- randomized offline target set ---------------------------------------------------------------


def _plan_and_verify(model, solver, q_view, oracle, targets, self_checks=3):
    """Plan each (x, y, z, yaw) gripper-down target: view -> travel pose above it (z >= 6 cm) by IK, then
    a straight vertical descent. Every plan the checker accepts is re-checked by the oracle: no table
    contact, the 4 cm margin outside the descent (straight joint line AND equal-rate servo path), the
    tool point never under the target height, and (first `self_checks` plans) no new self-contact."""
    heights, self_pairs = oracle
    ok = lambda q: not model.collisions(q).any
    accepted = refused = unreachable = 0
    failures = []
    for i, (x, y, z, yaw) in enumerate(targets):
        z_travel = max(z, 0.06)
        r = solver.solve_pose(down(x, y, z_travel, yaw), q_view, accept=ok, nearest=True)
        if not r.accepted:
            unreachable += 1
            continue
        travel = swept.move_clearance(model, q_view, r.angles)
        descent = None
        if z < z_travel:
            path = swept.straight_line(solver, down(x, y, z_travel, yaw), down(x, y, z, yaw), r.angles)
            if path is None:
                unreachable += 1
                continue
            descent = (path, swept.path_clearance(model, path, low_ok_from=0))
        if not travel.ok or (descent is not None and not descent[1].ok):
            refused += 1
            continue
        accepted += 1
        known = self_pairs(q_view)
        check_self = accepted <= self_checks  # the unpruned self check costs ~16 ms per sample
        for k, q in enumerate(np.vstack([_fine(q_view, r.angles), swept.servo_path(q_view, r.angles, FINE_STEP)])):
            h, _ = heights(q)
            if min(h.values()) < swept.DEFAULT_MARGIN_M - 1e-4:
                failures.append((i, "travel", min(h, key=h.get), min(h.values())))
            if check_self and k % 4 == 0 and self_pairs(q) - known:
                failures.append((i, "travel self", self_pairs(q) - known))
        if descent is not None:
            fine = swept.densify_path(descent[0], FINE_STEP)[0]
            for k, q in enumerate(fine):
                h, p = heights(q)
                tool_low = min(v for n, v in h.items() if n in swept.TOOL_LINKS or n.startswith("camera"))
                arm_low = min((v for n, v in h.items() if not (n in swept.TOOL_LINKS or n.startswith("camera"))), default=1.0)
                if tool_low < 0.0 or arm_low < swept.DEFAULT_MARGIN_M - 1e-4 or p[2] < z - 0.0011:
                    failures.append((i, "descent", tool_low, arm_low, p[2]))
                if check_self and k % 4 == 0 and self_pairs(q) - known:
                    failures.append((i, "descent self", self_pairs(q) - known))
    return accepted, refused, unreachable, failures


def test_randomized_workspace_box_targets_every_accepted_plan_is_collision_free(model, solver, q_view, oracle):
    """200 targets in robot-pick's workspace box (x 0.05-0.30, y +-0.22, z 0.01-0.30), any jaw turn.
    Most of the box is out of reach with the gripper vertical (it reaches z <= ~0.10): 2026-12-06,
    20 accepted, 179 unreachable or colliding at the target, 1 refused by the swept check."""
    rng = np.random.default_rng(2026)
    targets = [(rng.uniform(0.05, 0.30), rng.uniform(-0.22, 0.22), rng.uniform(0.01, 0.30), rng.uniform(-math.pi, math.pi))
               for _ in range(200)]
    accepted, refused, unreachable, failures = _plan_and_verify(model, solver, q_view, oracle, targets)
    print(f"box: accepted {accepted}, refused {refused}, unreachable {unreachable}")
    assert failures == []
    assert accepted >= 15, f"only {accepted} plans accepted: the test would be vacuous"


def test_randomized_reachable_band_targets_every_accepted_plan_is_collision_free(model, solver, q_view, oracle):
    """40 targets where a vertical gripper reaches (x 0.10-0.22, y +-0.12, z 0.01-0.09, jaws near the
    config yaw), so most plans are accepted and the oracle has real work."""
    rng = np.random.default_rng(7)
    targets = [(rng.uniform(0.10, 0.22), rng.uniform(-0.12, 0.12), rng.uniform(0.01, 0.09), -1.47 + rng.uniform(-0.8, 0.8))
               for _ in range(40)]
    accepted, refused, unreachable, failures = _plan_and_verify(model, solver, q_view, oracle, targets, self_checks=4)
    print(f"band: accepted {accepted}, refused {refused}, unreachable {unreachable}")
    assert failures == []
    assert accepted >= 20, f"only {accepted} plans accepted: the test would be vacuous"
