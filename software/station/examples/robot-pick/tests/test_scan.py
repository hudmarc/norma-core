"""The field scan (app/scan.py) offline: frame/pose pairing, the blur and speed filters, de-duplication across
frames, the sweep's safety checks, and the whole swipe on fakes. No API, no cameras, no models."""
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from robot_pick import load_config
from robot_pick.app import scan
from robot_pick.app.scan import BinKeeper, Frame, StateSample
from robot_pick.arm.driver import Plan
from robot_pick.arm.safety import SafeArm
from robot_pick.kin.urdf_model import RobotModel
from robot_pick.memory.db import ObjectDB
from robot_pick.perception.objects import ObjectObs

MODEL = RobotModel.from_file(Path(__file__).with_name("elrobot_model.urdf"))
CFG = load_config()
LOOK = np.r_[np.radians(CFG["poses"]["look"]["joints_deg"]), 0.0]


def _q(j1_deg: float) -> np.ndarray:
    q = LOOK.copy()
    q[0] = math.radians(j1_deg)
    return q


def _samples(t0=100.0, t1=101.0, j0=-35.0, j1=35.0, n=11):
    ts = np.linspace(t0, t1, n)
    return [StateSample(t, _q(j0 + (j1 - j0) * (t - t0) / (t1 - t0)), MODEL.tcp(_q(j0 + (j1 - j0) * (t - t0) / (t1 - t0))))
            for t in ts]


def _frame(t_grab, sharp=100.0, j1=0.0, b=0):
    img = np.zeros((4, 4, 3), np.uint8)
    return Frame(img, img, t_grab, sharp, j1, b)


def _obs(x, y, label="strawberry", score=0.5, colour="red", n=200, top=0.03):
    return ObjectObs(label, score, (0, 0, 10, 10), np.array([x, y, top / 2]), top, (0.03, 0.025, top), 0.0,
                     (0.0, 0.0, 0.0), colour, n)


# -- pairing -----------------------------------------------------------------------------------------

def test_interp_pose_between_readings():
    s = _samples()  # J1 -35 -> +35 deg over 1 s: 70 deg/s, a reading every 0.1 s
    q, tcp, speed, gap = scan.interp_pose(s, 100.55, fk=MODEL.tcp)
    assert math.degrees(q[0]) == pytest.approx(3.5, abs=1e-6)  # halfway between the readings at 0.0 and 7.0 deg
    assert speed == pytest.approx(70.0, rel=1e-6)
    assert gap == pytest.approx(0.05, abs=1e-9)
    assert np.allclose(tcp, MODEL.tcp(q), atol=1e-9)  # the model's own J1 axis, not a guess


def test_interp_pose_without_fk_turns_about_the_base_axis():
    s = _samples()
    q, tcp, _, _ = scan.interp_pose(s, 100.52)
    assert np.allclose(tcp[:3, 3], MODEL.tcp(q)[:3, 3], atol=2e-3)  # 1.5 mm off-axis in this URDF: < 2 mm


def test_interp_pose_keeps_the_apis_pose_at_a_reading():
    s = _samples()
    off = np.eye(4)
    off[:3, 3] = [0.002, -0.001, 0.0]  # the API's pose differs a little from our model's
    for x in s:
        x.tcp = off @ x.tcp
    q, tcp, _, _ = scan.interp_pose(s, s[4].t, fk=MODEL.tcp)
    assert np.allclose(tcp, s[4].tcp, atol=1e-9)


def test_j1_speed_survives_repeated_readings():
    """/arms returns the latest station frame: polls every 20 ms see a value that changes every 50 ms, so it
    repeats 2-3 times and then jumps. Adjacent pairs would read 0 or 2.5x the speed; the window slope does not."""
    true_deg_s, ts = 20.0, np.arange(100.0, 102.0, 0.02)
    stale = np.floor((ts - 100.0) / 0.05) * 0.05 + 100.0  # the station frame each poll returns
    s = [StateSample(t, _q(-35 + true_deg_s * (ts_f - 100.0)), None) for t, ts_f in zip(ts, stale)]
    for t in np.arange(100.3, 101.7, 0.013):
        assert scan.j1_speed(s, t) == pytest.approx(true_deg_s, rel=0.15)
    still = [StateSample(t, _q(-35.0), None) for t in ts]
    assert scan.j1_speed(still, 101.0) == pytest.approx(0.0, abs=1e-9)


def test_pair_frames_uses_the_exposure_time_not_the_grab_time():
    s = _samples()
    f = _frame(100.56)
    scan.pair_frames([f], s, camera_latency_s=0.06, fk=MODEL.tcp)
    assert f.t == pytest.approx(100.50)
    assert math.degrees(f.q[0]) == pytest.approx(0.0, abs=1e-6)  # where J1 was 60 ms before the grab
    assert np.allclose(f.tcp, MODEL.tcp(f.q), atol=1e-9)


def test_pair_frames_outside_the_readings_clamps_and_reports_the_gap():
    s = _samples()
    f, g = _frame(99.0), _frame(102.0)
    scan.pair_frames([f, g], s, camera_latency_s=0.0)
    assert math.degrees(f.q[0]) == pytest.approx(-35.0) and f.gap_s == pytest.approx(1.0)
    assert math.degrees(g.q[0]) == pytest.approx(35.0) and g.gap_s == pytest.approx(1.0)
    kept = scan.select_frames([f, g], max_speed_deg_s=1000, min_sharpness_ratio=0.0, max_gap_s=0.25)
    assert kept == [] and "no joint reading" in f.why


# -- blur / speed filter ------------------------------------------------------------------------------

def _texture(seed=0, h=540, w=960):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (h // 8, w // 8), dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _motion_blur(img, px):
    k = np.zeros((1, px), np.float32)
    k[0, :] = 1.0 / px
    return cv2.filter2D(img, -1, k)


def test_sharpness_falls_with_motion_blur():
    img = _texture()
    s0, s5, s15 = (scan.sharpness(x) for x in (img, _motion_blur(img, 5), _motion_blur(img, 15)))
    assert s0 > s5 > s15
    assert s15 < 0.5 * s0


def test_sharpness_ignores_the_bottom_rows_where_the_jaws_hang():
    img = _motion_blur(_texture(), 15)
    jaws = img.copy()
    jaws[int(0.7 * img.shape[0]):] = _texture(1)[int(0.7 * img.shape[0]):]  # sharp jaws in the bottom 30 %
    assert scan.sharpness(jaws) == pytest.approx(scan.sharpness(img))


def test_sharpness_on_a_recorded_frame_if_present():
    p = Path(__file__).resolve().parents[1] / "calib" / "pairs" / "00_L.png"
    if not p.is_file():
        pytest.skip("no recorded calibration pair here (calib/pairs is not in git)")
    img = cv2.imread(str(p))
    assert scan.sharpness(_motion_blur(img, 25)) < 0.6 * scan.sharpness(img)


def test_select_frames_drops_fast_and_blurred_frames():
    s = _samples(j0=-35, j1=35)
    frames = [_frame(t) for t in (100.0, 100.3, 100.5, 100.7, 101.0)]
    scan.pair_frames(frames, s, camera_latency_s=0.0)
    for f in frames:  # the sweep's ends stand still; in between J1 turns
        if f.t in (100.0, 101.0):
            f.speed_deg_s = 0.0
    frames[0].sharpness, frames[-1].sharpness = 100.0, 200.0  # still references at both ends
    frames[1].sharpness, frames[2].sharpness, frames[3].sharpness = 90.0, 60.0, 150.0
    kept = scan.select_frames(frames, max_speed_deg_s=80, min_sharpness_ratio=0.5)
    # frame 2 at J1 0: reference interpolated 150 -> 60 < 75 = blurred; frame 1 at -14: ref 130, 90 >= 65
    assert [f.t for f in kept] == [100.0, 100.3, 100.7, 101.0]
    assert "blurred" in frames[2].why
    kept = scan.select_frames(frames, max_speed_deg_s=50, min_sharpness_ratio=0.5)  # 70 deg/s is too fast
    assert [f.t for f in kept] == [100.0, 101.0]
    assert "turning 70 deg/s" in frames[1].why


def test_bins_and_keeper_keep_the_sharpest_frame_per_bin():
    c = scan.sweep_bins(-35, 35, every_deg=14, max_frames=6)
    assert np.allclose(c, [-35, -21, -7, 7, 21, 35])
    assert len(scan.sweep_bins(-35, 35, every_deg=10, max_frames=5)) == 5  # capped
    k = BinKeeper(c)
    for t, j1, sh in [(0, -35, 50), (1, -34, 80), (2, -30, 60), (3, -20, 40), (4, -22, 70), (5, 35, 10)]:
        k.offer(_frame(t, sh, j1, scan.bin_of(j1, c)))
    assert [(f.bin, f.t_grab) for f in k.frames()] == [(0, 1), (1, 4), (5, 5)]
    assert k.seen == 6


# -- de-duplication across frames ---------------------------------------------------------------------

def test_merge_frames_dedups_one_object_seen_in_several_frames():
    per_frame = [
        [_obs(0.150, 0.050, score=0.4), _obs(0.200, -0.100, "cube", colour="blue")],
        [_obs(0.155, 0.046, score=0.6), _obs(0.203, -0.098, "cube", colour="blue")],
        [_obs(0.148, 0.053, "red strawberry", score=0.5)],
        [_obs(0.150, 0.090, score=0.7)],  # another strawberry, 4 cm away: not merged
    ]
    m = scan.merge_frames(per_frame, radius=0.02)
    by = sorted(m, key=lambda g: (g.obs.label, g.obs.centroid[1]))
    assert len(m) == 3
    cube, s1, s2 = by[0], by[1], by[2]
    assert cube.obs.label == "cube" and cube.frames == [0, 1]
    assert s1.frames == [0, 1, 2] and s1.obs.label == "strawberry"  # the name seen most
    assert s1.obs.centroid[:2] == pytest.approx([0.150, 0.050], abs=1e-9)  # median of the sightings
    assert s1.obs.score == pytest.approx(0.6)
    assert s2.frames == [3]


def test_merge_frames_never_merges_two_objects_of_one_frame_or_other_colours():
    per_frame = [[_obs(0.15, 0.05), _obs(0.16, 0.05)],  # two berries 1 cm apart in one frame: two objects
                 [_obs(0.15, 0.05, colour="red"), _obs(0.151, 0.05, "strawberry", colour="green")]]
    m = scan.merge_frames(per_frame, radius=0.02)
    assert len(m) == 3
    assert sorted(len(g.frames) for g in m) == [1, 1, 2]
    assert all(len({o.colour for o in g.members}) == 1 for g in m)


def test_drop_jaws_uses_where_the_tool_is_in_that_frame():
    tcp = MODEL.tcp(_q(30.0))  # tool swung to J1 +30
    x, y = tcp[0, 3], tcp[1, 3]
    objs = [_obs(x + 0.01, y, "toy", top=0.06), _obs(x + 0.01, y, "strawberry", top=0.03), _obs(0.095, 0.002, "toy", top=0.06)]
    kept = scan.drop_jaws(objs, tcp, r=0.045)
    assert [o.label for o in kept] == ["strawberry", "toy"]  # the jaws went; a tall thing where the jaws were at J1 0 stays


# -- the sweep passes SafeArm -------------------------------------------------------------------------

class _SolveAtSeed:
    """The arm API's IK, as far as move_to_joints needs it: solved where it was seeded."""

    def solve(self, T, gripper, q_start, execute=False, speed=None, accel=None, seed=None):
        return Plan(T, np.asarray(q_start, float), np.asarray(seed, float), gripper, True, "", {}), {}


class _TwinArm:
    simulated = True

    def __init__(self, q):
        self.q = np.asarray(q, float).copy()
        self.http = _SolveAtSeed()
        self.executed = []

    def state(self):
        return SimpleNamespace(q=self.q.copy(), tcp=MODEL.tcp(self.q), gripper=0.6, motors=[])

    def execute(self, plan, speed, accel=10):
        self.executed.append((plan.q_start.copy(), plan.q_goal.copy(), speed))
        self.q = plan.q_goal.copy()
        return {"status": "reached"}


def test_every_leg_of_the_sweep_passes_safearm():
    arm = _TwinArm(LOOK)
    safe = SafeArm(arm, MODEL, CFG, out=lambda *_: None)
    half = scan.scan_cfg(CFG)["sweep_deg"]
    for j1 in (-half, half, 0.0):
        r = scan._slow(safe, lambda: safe.move_to_joints(_q(j1)[:7], label="scan leg"), 0.15) if j1 == half else \
            safe.move_to_joints(_q(j1)[:7], label="scan leg")
        assert r["ok"], r
    assert [round(math.degrees(g[0])) for _, g, _ in arm.executed] == [-35, 35, 0]
    normal = int(round(CFG["safety"]["speed_fraction"] * 1500))
    assert arm.executed[1][2] == min(225, normal) and safe.speed == normal  # the sweep slowed, then restored
    assert arm.executed[0][2] == normal and arm.executed[2][2] == normal
    for _, g, _ in arm.executed:  # only J1 moved
        assert np.allclose(g[1:7], LOOK[1:7])


# -- the whole swipe on fakes -------------------------------------------------------------------------

class _MovingArm:
    """A real-looking arm: move_to_joints takes time, J1 turns at a constant speed, state() reads it."""

    simulated = True

    def __init__(self, q, deg_s=300.0):
        q = np.asarray(q, float).copy()
        self.segments = [(0.0, 0.0, q, q)]  # (t0, t1, q0, q1): the whole motion history, for the test's truth
        self.deg_s = deg_s
        self.lock = threading.Lock()

    def q_at(self, t):
        with self.lock:
            t0, t1, q0, q1 = next(s for s in reversed(self.segments) if s[0] <= t or s is self.segments[0])
        w = 1.0 if t1 <= t0 else float(np.clip((t - t0) / (t1 - t0), 0, 1))
        return q0 + w * (q1 - q0)

    def state(self):
        q = self.q_at(time.time())
        return SimpleNamespace(q=q, tcp=MODEL.tcp(q), gripper=0.6, motors=[])

    def move(self, q7):
        q = self.q_at(time.time())
        goal = q.copy()
        goal[:7] = q7
        dur = math.degrees(np.abs(goal - q).max()) / self.deg_s
        with self.lock:
            now = time.time()
            self.segments.append((now, now + dur, q, goal))
        time.sleep(dur)
        return {"ok": True, "status": "reached"}


class _FakeSafe:
    def __init__(self, arm, fail=None):
        self.arm, self.model, self.speed, self.max_delta_deg = arm, MODEL, 450, 120
        self.fail, self.labels = fail, []

    def move_to_joints(self, q7, *, label=""):
        self.labels.append(label)
        if self.fail and self.fail in label:
            return {"ok": False, "status": "blocked", "problems": ["test"]}
        return self.arm.move(q7)


class _FakeCam:
    """~100 frames/s of texture; remembers when each frame was grabbed."""

    def __init__(self):
        self.img = _texture(h=270, w=480)

    def read(self):
        t = time.time()
        time.sleep(0.01)
        return self.img, self.img, t


def _fake_scene(arm):
    return SimpleNamespace(arm=arm, cam=_FakeCam(), db=ObjectDB(":memory:"), cfg=CFG, rerun=False, server=None)


def _fake_locate(scene, f, prompts, cameras):
    """Two objects fixed on the table, seen from wherever the frame is (a little noise per frame)."""
    rng = np.random.default_rng(int(f.t * 1000) % 2**32)
    K = np.array([[700.0, 0, 480], [0, 700, 270], [0, 0, 1]])
    objs = [_obs(0.15 + rng.normal(0, 0.003), 0.05 + rng.normal(0, 0.003)),
            _obs(0.20 + rng.normal(0, 0.003), -0.10, "cube", colour="blue")]
    return {"objects": objs, "dets": [], "located": [], "L": np.zeros((270, 480, 3), np.uint8),
            "depth": np.full((270, 480), 0.2, np.float32), "K": K, "T_bc": f.tcp @ np.eye(4), "ms": {"depth": 1, "detect": 1}}


def test_scan_field_on_fakes(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "locate_frame", _fake_locate)
    cfg = {**CFG, "scan": {**CFG["scan"], "camera_latency_s": 0.0, "state_latency_s": 0.0, "tail_s": 0.1,
                           "max_speed_deg_s": 1000.0, "min_sharpness_ratio": 0.0}}
    arm = _MovingArm(LOOK, deg_s=200.0)  # the 70 deg sweep takes 0.35 s
    safe = _FakeSafe(arm)
    scene = _fake_scene(arm)
    r = scan.scan_field(cfg, safe, scene, ["strawberry"], out=lambda *_: None, out_dir=tmp_path)
    assert r["ok"], r["status"]
    assert [n for n, _ in r["moves"]] == ["sweep start", "sweep", "back to centre"]
    assert math.degrees(arm.q_at(time.time())[0]) == pytest.approx(0.0)  # back in the centre
    frames = [v["frame"] for v in r["views"]]
    j1 = [math.degrees(f.q[0]) for f in frames]
    assert len(frames) >= 3 and min(j1) < -20 and max(j1) > 20  # frames spread over the sweep
    for f in frames:  # each frame paired with the joints at its own time (no latency in the fake)
        assert math.degrees(f.q[0]) == pytest.approx(math.degrees(arm.q_at(f.t)[0]), abs=3.0)
        assert np.allclose(f.tcp, MODEL.tcp(f.q), atol=1e-6)
    labels = sorted(m.obs.label for m in r["objects"])
    assert labels == ["cube", "strawberry"]  # de-duplicated across every frame
    assert all(len(m.frames) == len(frames) for m in r["objects"])
    assert len(scene.db.list()) == 2 and sorted(r["ids"]) == sorted(o["id"] for o in scene.db.list())
    assert r["sheet"] is not None and Path(r["sheet"]).is_file()
    lines = []
    scan.print_scan(r, out=lines.append)
    assert any(f"seen in {len(frames)}/" in s for s in lines)


def test_scan_field_stops_moving_when_the_sweep_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "locate_frame", _fake_locate)
    cfg = {**CFG, "scan": {**CFG["scan"], "tail_s": 0.05}}
    arm = _MovingArm(_q(-35.0))  # already at the sweep's start: straight to the sweep
    safe = _FakeSafe(arm, fail="sweep J1")
    r = scan.scan_field(cfg, safe, _fake_scene(arm), ["strawberry"], out=lambda *_: None, out_dir=tmp_path)
    assert not r["ok"]
    assert [n for n, _ in r["moves"]] == ["sweep"]  # no return move after a refused sweep
    assert len(safe.labels) == 1


def test_scan_refuses_a_sweep_wider_than_one_move_may_turn():
    arm = _MovingArm(LOOK)
    safe = _FakeSafe(arm)
    r = scan.scan_field(CFG, safe, _fake_scene(arm), [], sweep_deg=65, out=lambda *_: None)
    assert not r["ok"] and "single-move limit" in r["problems"][0] and safe.labels == []
    lines = []
    scan.print_scan(r, out=lines.append)  # the CLI prints a refused scan without crashing
    assert any("BLOCKED" in s and "single-move limit" in s for s in lines)


def test_rerun_logging_uses_the_api_correctly():
    rr = pytest.importorskip("rerun")
    rr.init("robot_pick_scan_test")
    rr.memory_recording()
    f = _frame(1.0)
    f.t, f.q, f.tcp, f.speed_deg_s = 1.0, LOOK, MODEL.tcp(LOOK), 0.0
    v = _fake_locate(None, f, [], [])
    v["frame"] = f
    m = scan.merge_frames([v["objects"]])
    msgs = []
    scan.log_rerun([v], m, [StateSample(0.0, LOOK, MODEL.tcp(LOOK)), StateSample(1.0, LOOK, MODEL.tcp(LOOK))],
                   out=msgs.append)
    assert msgs == []  # no "Rerun logging failed"


def test_cli_parses_scan(capsys):
    from robot_pick.app import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["scan", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "--backend" in out and "--sweep" in out and "--rerun" in out
