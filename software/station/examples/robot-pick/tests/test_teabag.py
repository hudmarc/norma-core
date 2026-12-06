"""Tea bag by its green tab into the cup (app/teabag.py): offline, no arm API, no cameras."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
from offline_twin import LOOK, twin_safe

from robot_pick import load_config
from robot_pick.app import scene, teabag
from robot_pick.arm.driver import down
from robot_pick.arm.safety import SafeArm
from robot_pick.perception.detect import Box2D

CFG = load_config()
CUP = teabag.Cup(np.array([0.069, 0.174, 0.045]), 0.09, 0.04)  # the paper cup where it stood (9 cm high, 8 across)


@pytest.fixture(scope="module")
def twin():
    """The planner's twin, offline, with the arm's mesh points for the keep-out checks (scene._sim fills these)."""
    sim = twin_safe(CFG, LOOK)
    tc = sim.tool_clearance
    assert tc is not None, "meshes needed for the keep-out checks"
    scene._SIM.clear()
    scene._SIM.update(safe=sim, pts={k: V[:: max(1, len(V) // 300)] for k, V in tc.verts.items()}, cam=tc.camera)
    yield sim
    scene._SIM.clear()


# -- tab localisation ------------------------------------------------------------------------------------------------

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def camera(at=(0.12, 0.0, 0.22), tilt_deg=8.0):
    """Left camera -> BASE: looking down (optical axis -Z), leaned a little like the look pose."""
    R = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]], float).T  # columns: camera x, y, z in BASE
    a = math.radians(tilt_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    T = np.eye(4)
    T[:3, :3] = R @ Rx
    T[:3, 3] = at
    return T


def render_tab(T_bc, centre, length, width, yaw, z=0.002, shape=(480, 640)):
    """The pixels whose ray meets the plane z inside the rotated rectangle."""
    H, W = shape
    v, u = np.mgrid[0:H, 0:W]
    P = teabag._rays_to_plane(u.ravel(), v.ravel(), K, T_bc, z)
    d = P[:, :2] - np.asarray(centre)
    a = d @ [math.cos(yaw), math.sin(yaw)]
    b = d @ [-math.sin(yaw), math.cos(yaw)]
    inside = (np.abs(a) <= length / 2) & (np.abs(b) <= width / 2)
    return inside.reshape(H, W).astype(np.uint8)


@pytest.mark.parametrize("centre,yaw_deg", [((0.16, -0.03), 30), ((0.13, 0.04), -60), ((0.18, 0.01), 85)])
def test_tab_centre_and_narrow_side_from_a_synthetic_mask(centre, yaw_deg):
    T = camera()
    m = render_tab(T, centre, 0.025, 0.015, math.radians(yaw_deg))
    assert m.sum() > 100
    tab = teabag.tab_from_mask(m, K, T, z=0.002)
    assert np.linalg.norm(tab.xy - centre) < 0.0015
    assert abs(tab.length - 0.025) < 0.002 and abs(tab.width - 0.015) < 0.002
    assert abs(math.remainder(tab.yaw - math.radians(yaw_deg), math.pi)) < math.radians(4)


def test_tab_found_by_its_green_pixels_near_the_tea_bag():
    import cv2

    T = camera()
    img = np.full((480, 640, 3), 200, np.uint8)  # grey table
    bag_px = render_tab(T, (0.15, 0.03), 0.06, 0.05, 0.2)
    img[bag_px > 0] = (170, 200, 215)  # light brown bag (BGR)
    tab_px = render_tab(T, (0.17, -0.03), 0.025, 0.015, math.radians(20))
    img[tab_px > 0] = (40, 160, 40)  # green tab
    ys, xs = np.nonzero(bag_px)
    bag_box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    r = {"image": img, "K": K, "T_base_cam": T,
         "detections": [("L", Box2D("tea bag", 0.5, bag_box), None)]}  # the detector found the bag, not the tab
    cfg = copy.deepcopy(CFG)
    cfg.setdefault("teabag", {})["tab_search_px"] = 200
    tab, bag, how = teabag.find_tab(cfg, r)
    assert tab is not None and "green" in how
    assert np.linalg.norm(tab.xy - (0.17, -0.03)) < 0.002
    assert abs(tab.width - 0.015) < 0.003
    hang, _ = teabag.hang_from(teabag.tcfg(cfg), tab, bag)  # the bag's far corner from the tab, on the table
    assert 0.07 <= hang <= 0.12
    # a tab box from the detector narrows the search to it
    ys, xs = np.nonzero(tab_px)
    r["detections"].append(("L", Box2D("green tab", 0.3, (xs.min(), ys.min(), xs.max(), ys.max())), None))
    tab2, _, how2 = teabag.find_tab(cfg, r)
    assert "tab box" in how2 and np.linalg.norm(tab2.xy - (0.17, -0.03)) < 0.002
    # the detector named the tag something else ('blueberry') and boxed nothing as the bag: its green box is the tab
    r3 = {**r, "detections": [("L", Box2D("blueberry", 0.4, (xs.min() - 3, ys.min() - 3, xs.max() + 3, ys.max() + 3)), None),
                              ("L", Box2D("cup", 0.6, (10, 10, 200, 200)), None)]}
    tab3, bag3, how3 = teabag.find_tab(cfg, r3)
    assert tab3 is not None and bag3 is None and np.linalg.norm(tab3.xy - (0.17, -0.03)) < 0.002
    # no green anywhere: no tab
    r2 = {**r, "image": cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
          "detections": r["detections"][:1]}
    assert teabag.find_tab(cfg, r2)[0] is None


# -- the grip --------------------------------------------------------------------------------------------------------

class FakeServoGripper:
    """A simulated gripper with the ST3215's overload rule on a simulated clock: closing on a 0.4 mm tab, the servo
    pushes at its torque cap once the jaws stop; > 25 % output for 2 s = overload (status 0x20)."""

    simulated = True

    def __init__(self):
        self.frac, self.cap, self.t, self.over_s, self.tripped, self.log = 0.4, 50.0, 0.0, 0.0, False, []
        self.stop_frac = 0.06 + 0.4 / 50  # the jaws meet at ~0.06; the tab keeps them 0.4 mm further apart

    def _run(self, dt):
        pushing = self.frac <= self.stop_frac + 1e-9
        if pushing and self.cap > 25:
            self.over_s += dt
            self.tripped |= self.over_s >= 2.0
        elif pushing:
            self.over_s = 0.0
        self.t += dt

    def set_gripper(self, open_, speed=300, max_load_pct=None):
        self.cap = 50.0 if max_load_pct is None else float(max_load_pct)
        self.log.append((float(open_), self.cap))
        travel = abs(self.frac - max(open_, self.stop_frac)) * 50 / 20  # ~20 mm/s
        self.frac = max(open_, self.stop_frac)
        self._run(travel)
        self._run(0.35)  # the API's settle window before it reports
        return {"status": "stalled" if open_ < self.stop_frac else "reached"}

    def state(self):
        return SimpleNamespace(gripper=self.frac, q=np.zeros(8), motors=[])


def gripper_safe(arm):
    return SafeArm(arm, twin_safe(CFG).model, CFG, real=False, out=lambda *_: None, work_area=None)


def cfg_with(**kw):
    c = copy.deepcopy(CFG)
    c["teabag"] = {**(c.get("teabag") or {}), **kw}
    return c


def test_grip_closes_at_the_grip_cap_then_holds_at_the_hold_cap_without_overload():
    arm = FakeServoGripper()
    r = teabag.grip_tab(gripper_safe(arm), cfg_with(grip_load_pct=70, hold_load_pct=20, api_max_load_pct=70))
    assert [c for _, c in arm.log] == [70, 20] and all(g == teabag.DEFAULTS["close_frac"] for g, _ in arm.log)
    assert r["ok"] and r["caps"] == (70, 20) and r["holding"]
    arm._run(30.0)  # held for half a minute at the hold cap
    assert not arm.tripped and arm.over_s < 2.0


def test_grip_cap_is_clamped_to_what_the_arm_api_accepts():
    arm = FakeServoGripper()
    r = teabag.grip_tab(gripper_safe(arm), cfg_with(grip_load_pct=70, hold_load_pct=20))  # api_max_load_pct default 50
    assert [c for _, c in arm.log] == [50, 20] and r["caps"] == (50, 20)


def test_without_the_hold_recommand_the_servo_would_overload():
    arm = FakeServoGripper()
    arm.set_gripper(0.0, max_load_pct=70)
    arm._run(3.0)
    assert arm.tripped


class PromptingSafe:
    """Records each gripper command and whether it would have asked for 'go' (real arm, auto off)."""

    def __init__(self, fail_first=False, first=None):
        self.auto, self.calls, self.fail_first, self.first = False, [], fail_first, first
        self.arm = SimpleNamespace(state=lambda: SimpleNamespace(gripper=0.07))

    def gripper(self, frac, max_load_pct=None):
        self.calls.append((frac, max_load_pct, self.auto))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("connection reset")
        if self.first is not None and len(self.calls) == 1:
            return self.first
        return {"ok": True, "status": "stalled", "motion": {"status": "stalled"}}


def test_the_hold_follows_without_a_prompt_even_when_the_close_failed():
    s = PromptingSafe()
    teabag.grip_tab(s, cfg_with(grip_load_pct=70, hold_load_pct=20, api_max_load_pct=70))
    assert [(c, a) for _, c, a in s.calls] == [(70, False), (20, True)] and s.auto is False
    s = PromptingSafe(fail_first=True)
    with pytest.raises(RuntimeError):
        teabag.grip_tab(s, CFG)
    assert [c for _, c, _ in s.calls] == [50, 20] and s.auto is False


@pytest.mark.parametrize("first", [{"ok": False, "status": "cancelled"},  # the operator did not type 'go'
                                   {"ok": False, "status": "held", "motion": {"status": "held"}},  # SPACE: HOLD stands
                                   {"ok": False, "status": "stopped", "problems": ["the operator pressed Stop"]}])
def test_no_hold_recommand_after_a_close_that_was_not_done(first):
    s = PromptingSafe(first=first)
    r = teabag.grip_tab(s, CFG)
    assert len(s.calls) == 1 and not r["ok"] and r["status"] == first["status"]


# -- the place, checked in the twin ----------------------------------------------------------------------------------

TABS = [(0.12, -0.02), (0.14, 0.03), (0.16, -0.06), (0.18, -0.03), (0.20, 0.0)]


@pytest.mark.parametrize("xy", TABS)
def test_whole_run_passes_the_twin_checks(twin, xy):
    tab = teabag.Tab(np.array(xy), 0.002, 0.3, 0.025, 0.015)
    p = teabag.plan_teabag(CFG, twin, LOOK, tab, CUP, 0.07)
    assert p["ok"], p.get("problem")
    names = [s[0] for s in p["steps"]]
    kinds = [s[1] for s in p["steps"]]
    assert kinds.index("grip") < names.index("straight up") < kinds.index("pause") < names.index("over the cup")
    assert p["steps"][kinds.index("pause")][2] == 2.0  # held still 2 s once lifted
    i = p["info"]
    assert i["z_carry"] >= CUP.top_z + 0.07  # the hanging bag clears the rim while carried
    x, y, z = i["release_at"]
    d = math.hypot(x - CUP.centroid[0], y - CUP.centroid[1])
    assert d >= CUP.radius + 0.008 and z > CUP.top_z  # the tab is let go outside the cup wall, above the rim
    replay(twin, p, tab)


def replay(sim, p, tab, hang=0.07):
    """Run the plan's joint targets again in a fresh twin state: every move passes SafeArm, no arm point enters the
    cup's cylinder, and the hanging bag (until it is in the cup) never crosses the cup wall."""
    t = teabag.tcfg(CFG)
    sim.arm.q = np.array(LOOK, float)
    keep = [teabag.cup_keepout(CUP, t["cup_margin_m"])]
    hanging = False
    for name, kind, payload, _ in p["steps"]:
        if kind == "grip":
            sim.gripper(0.0)
            hanging = True
        if kind != "move":
            continue
        if name.startswith("tab out"):
            hanging = False  # the bag is in the cup; the string slides over the rim
        for q in payload:
            q0 = sim.arm.q.copy()
            r = sim.move_to_joints(q, label=name)
            assert r["ok"], (name, r)
            qs = scene._path(q0, sim.arm.q.copy())
            assert not scene._hits(sim, qs, keep), name
            if hanging and name != "straight up":
                for qq in qs:
                    pt = sim.model.tcp(qq)[:3, 3]
                    assert not teabag.bag_problem(pt, hang, CUP, [], t, table=False), name
        if name == "lower the bag in":
            pt = sim.model.tcp(sim.arm.q)[:3, 3]
            assert pt[2] - hang <= CUP.top_z - t["into_m"] + 1e-3  # the bag's bottom is in the cup
            assert pt[2] >= CUP.top_z + t["jaw_rim_clear_m"]  # the jaws above the rim
            assert math.hypot(pt[0] - CUP.centroid[0], pt[1] - CUP.centroid[1]) < CUP.radius - t["bag_radius_m"]


@pytest.mark.parametrize("xy,hang,into", [((0.12, -0.02), 0.12, 0.02), ((0.22, -0.05), 0.12, 0.02),
                                          ((0.14, 0.03), 0.07, 0.04)])
def test_a_longer_string_or_a_deeper_bag_still_passes(twin, xy, hang, into):
    cfg = cfg_with(into_m=into)
    tab = teabag.Tab(np.array(xy), 0.002, 0.3, 0.025, 0.015)
    p = teabag.plan_teabag(cfg, twin, LOOK, tab, CUP, hang)
    assert p["ok"], p.get("problem")
    x, y, z = p["info"]["release_at"]
    assert math.hypot(x - CUP.centroid[0], y - CUP.centroid[1]) >= CUP.radius + 0.008
    # carried for the longest hang, lowered for the shortest (config hang_m 0.07): the bag's bottom into_m inside
    assert p["info"]["z_carry"] >= CUP.top_z + hang
    assert p["info"]["z_in"] == pytest.approx(max(CUP.top_z - into + 0.07, CUP.top_z + 0.03))


def test_obstacles_keep_only_the_other_objects():
    mk = lambda label, xy, top, size: SimpleNamespace(label=label, centroid=np.array([*xy, top / 2]), top_z=top,  # noqa: E731
                                                       size=(size, size, top), yaw=0.0, cameras="LR", n_points=3000, score=0.5)
    objs = [mk("cup", (0.07, 0.172), 0.09, 0.08), mk("toy", (0.15, 0.03), 0.01, 0.05),
            mk("strawberry", (0.12, -0.10), 0.03, 0.03), mk("tab", (0.17, -0.03), 0.003, 0.02)]
    tab = teabag.Tab(np.array((0.17, -0.03)), 0.002, 0.3, 0.025, 0.015)
    bag = np.array([[0.12, 0.0], [0.18, 0.0], [0.18, 0.06], [0.12, 0.06]])
    scene.PICK_CONTEXT["others"] = ["sentinel"]
    boxes = teabag._obstacles(CFG, {"objects": [(i, o) for i, o in enumerate(objs)]}, CUP, tab, bag)
    assert [b[-1] for b in boxes] == ["strawberry"]
    assert scene.PICK_CONTEXT["others"] == ["sentinel"]  # the pick's context is left as it was


def test_jaws_below_the_rim_inside_the_cup_are_rejected(twin):
    pl = teabag.Planner(CFG, twin, CUP)
    twin.arm.q = np.array(LOOK, float)
    cx, cy = CUP.centroid[:2]
    cands = pl.postures(cx, cy, 0.06, twin.arm.q)
    assert cands, "the table has postures there"
    twin.arm.q = np.array(LOOK, float)
    bad = pl.check_move(cands[0], "into the cup")
    assert "cup" in bad


def test_bag_rules():
    t = teabag.tcfg(CFG)
    c = CUP
    inside = np.array([c.centroid[0] + 0.01, c.centroid[1], 0.14])
    assert teabag.bag_problem(inside, 0.07, c, [], t) == ""  # bottom 6 cm, in the opening
    on_wall = np.array([c.centroid[0] + c.radius, c.centroid[1], 0.14])
    assert "rim" in teabag.bag_problem(on_wall, 0.07, c, [], t)
    above = np.array([c.centroid[0] + c.radius, c.centroid[1], 0.19])
    assert teabag.bag_problem(above, 0.07, c, [], t) == ""  # carried over the rim
    away = np.array([0.15, -0.05, 0.12])
    assert teabag.bag_problem(away, 0.07, c, [], t) == ""
    assert "table" in teabag.bag_problem(np.array([0.15, -0.05, 0.06]), 0.07, c, [], t)


@pytest.mark.parametrize("blended", [False, True])
def test_a_checked_plan_runs_on_the_arm_in_order(twin, blended):
    """run_plan on a second twin as 'the arm' (blended: planned again in the planner's twin, one motion per step)."""
    cfg = cfg_with(hold_s=0.01, settle_s=0.01)
    cfg["motion"] = {**cfg.get("motion", {}), "blend": blended}
    tab = teabag.Tab(np.array((0.16, -0.04)), 0.002, 0.3, 0.025, 0.015)
    p = teabag.plan_teabag(cfg, twin, LOOK, tab, CUP, 0.07)
    assert p["ok"], p.get("problem")
    arm = twin_safe(cfg, LOOK, twin.model)
    grips = []
    real_gripper = arm.gripper
    arm.gripper = lambda frac, max_load_pct=None: grips.append((round(frac, 3), max_load_pct)) or real_gripper(frac, max_load_pct)
    assert teabag.run_plan(cfg, arm, p) == 0
    assert grips[1:3] == [(0.0, 50.0), (0.0, 20.0)]  # open, then close at the (API-clamped) grip cap, hold at 20 %
    assert grips[0][0] == pytest.approx(p["info"]["open_frac"], abs=1e-3) and grips[3][0] > 0.3  # let go at the end
    assert np.allclose(arm.arm.q[:7], np.radians([0, -60, 0, 30, 0, 90, 0])[:7] + [0, 0, 0, 0, 0, 0, arm.arm.q[6]], atol=0.02)


def test_cup_from_cup_xy_or_from_the_observation():
    c = teabag.find_cup(CFG, {"objects": []}, "cup", (0.069, 0.174))
    assert np.allclose(c.centroid[:2], (0.069, 0.174)) and c.top_z == 0.09 and c.radius == 0.04
    o = SimpleNamespace(label="cup", score=0.6, n_points=4000, top_z=0.085, size=(0.08, 0.075, 0.085), yaw=0.0,
                        centroid=np.array([0.07, 0.17, 0.04]), points=None, cameras="LR")
    c = teabag.find_cup(CFG, {"objects": [(1, o)]}, "cup")
    assert np.allclose(c.centroid[:2], (0.07, 0.17)) and c.top_z == 0.09  # known size, measured place


def test_cli_parses_teabag(capsys):
    from robot_pick.app import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["teabag", "--help"])
    assert e.value.code == 0 and "--cup-xy" in capsys.readouterr().out


def test_a_bag_hanging_too_far_for_this_cup_is_refused_with_the_limit(twin):
    tab = teabag.Tab(np.array((0.15, 0.0)), 0.002, 0.3, 0.025, 0.015)
    p = teabag.plan_teabag(CFG, twin, LOOK, tab, CUP, 0.16)
    assert not p["ok"] and "at most" in p["problem"]
    assert 0.08 < p["info"]["max_hang"] < 0.16
