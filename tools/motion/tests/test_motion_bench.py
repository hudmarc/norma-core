"""bench.py on synthetic telemetry (synth.py): every injected fault is found where it was put, and the clean
fixtures stay clean. Offline: files only. Needs the arm API env (numpy, placo via elrobot_ik) for FK:
    uv run --project software/station/examples/elrobot-ik-api python -m pytest tools/motion/tests
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench  # noqa: E402
import synth  # noqa: E402
from tlog import StepMapper, read_session, servo_arrays  # noqa: E402

pytest.importorskip("elrobot_ik")


@pytest.fixture(scope="module")
def kin():
    return bench.Kinematics(body=True)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """scenario name -> (Synth, path)."""
    d = tmp_path_factory.mktemp("synth")
    out = {}
    for name, fn in synth.SCENARIOS.items():
        s = fn()
        out[name] = (s, s.write(d / f"{name}.jsonl"))
    out["malformed"] = (None, synth.write_malformed(d / "malformed.jsonl"))
    return out


@pytest.fixture(scope="module")
def res(made, kin):
    """scenario name -> bench session result (one analyze() per file, shared FK model)."""
    cfg = bench.Config()
    return {name: bench.jsonable(bench.analyze_session(read_session(p), kin, cfg)) for name, (_, p) in made.items()}


def move(r, mid):
    return next(m for m in r["moves"] if m["id"] == mid)


# -- clean fixtures ----------------------------------------------------------------------------------------------------

def test_smooth_moves_are_clean(res):
    r = res["smooth"]
    su = r["summary"]
    assert su["moves"] == 2 and su["reached"] == 2 and su["success_rate"] == 1.0
    for m in r["moves"]:
        sm, a, c, h = m["smoothness"], m["accuracy"], m["clearance"], m["health"]
        assert sm["arrival_spread_ms"] < 100, sm
        assert sm["progress_spread_max"] < 0.1
        assert sm["path_dev_deg"] < 1.0
        assert sm["reversals"] == 0
        assert a["joint_err_max_deg"] < 0.1 and a["tool_err_mm"] < 1.0  # quantisation only
        assert a["goal_reg_err_max_steps"] <= 1
        assert m["ik"]["flip"] is False
        assert h["status_flags"] == {} and h["torque_drops"] == [] and h["frame_gaps_over_ms"] == 0
        assert m["commands"]["total"] == 4 and m["commands"]["by"] == {"torque": 1, "speed": 1, "accel": 1, "goal": 1}
        assert m["plan_ms"] == 42.0
        # the jaws reach lower than the tool point: body clearance is the binding one
        assert 0 < c["body_z_min_m"] < c["tool_z_min_m"]
        assert c["body_link"].startswith("Gripper")
    assert r["ik_flips_between_moves"] == [] and r["collapse_candidates"] == []
    assert r["volt_min"] == 12.4 and r["temp_max"] == 31.0 and r["status_flags"] == {}
    assert r["frame_gaps"]["over_100ms"] == 0 and r["frame_gaps"]["max_ms"] == pytest.approx(20.0, abs=0.5)
    assert r["plan_ms"]["n"] == 2 and r["plan_ms"]["p50"] == 42.0


def test_no_events_and_commanded_release_are_not_faults(res):
    r = res["no_events"]
    assert r["summary"]["moves"] == 0 and r["summary"]["success_rate"] is None and r["collapse_candidates"] == []
    r = res["commanded_release"]
    assert len(r["torque_drops"]) == 8 and all(d["commanded"] for d in r["torque_drops"])
    assert r["collapse_candidates"] == []


# -- faults ------------------------------------------------------------------------------------------------------------

def test_unsynchronized_move_shows_arrival_and_progress_spread(res):
    u = move(res["unsync"], "unsync-1")["smoothness"]
    s = move(res["smooth"], "smooth-1")["smoothness"]
    assert u["arrival_spread_ms"] > 300 > s["arrival_spread_ms"]
    assert u["progress_spread_max"] > 0.4 and s["progress_spread_max"] < 0.1
    assert u["path_dev_deg"] > 5.0
    assert u["arrival_first_last"][1] == 1  # J1 has the longest travel: it arrives last


def test_voltage_dip_collapse(made, res):
    s, _ = made["voltage_collapse"]
    r = res["voltage_collapse"]
    assert r["volt_min"] == 9.4 and r["volt_min_motors"] == list(range(1, 9))
    assert set(r["status_flags"]) == {str(i) for i in range(1, 9)}
    assert all(fl["voltage"]["first_t"] == pytest.approx(s.dip_t) for fl in r["status_flags"].values())
    cc = r["collapse_candidates"]
    assert sorted(d["motor"] for d in cc) == [2, 3]
    assert all(d["t"] == pytest.approx(s.dip_t) and d["sag_deg_1s"] > 5 and d["cmd_stream"] for d in cc)
    m = move(r, "vdip-1")
    assert m["status"] == "fault" and r["summary"]["success_rate"] == 0.0
    assert m["health"]["volt_min"] == 9.4 and m["health"]["collapse_candidates"] == 2


def test_overload_then_torque_off(made, res):
    s, _ = made["overload"]
    r = res["overload"]
    assert list(r["status_flags"]) == ["3"] and r["status_flags"]["3"]["overload"]["first_t"] == pytest.approx(s.overload_t)
    (d,) = r["collapse_candidates"]
    assert d["motor"] == 3 and d["t"] == pytest.approx(s.torque_off_t) and d["held_s"] > 2.0
    assert d["cmd_stream"] is False  # no cmd records: reported as a candidate, not a proven collapse


def test_frame_gap_and_failed_reads(res):
    r = res["frame_gap"]
    fg = r["frame_gaps"]
    assert fg["max_ms"] == pytest.approx(270, abs=1) and fg["over_100ms"] == 1
    assert fg["comm_records"] == {"frame_gap": 1} and fg["comm_gap_max_ms"] == pytest.approx(270, abs=1)
    assert r["failed_reads"] == {"5": 3, "6": 2}


def test_ik_flip_between_and_within_moves(res):
    r = res["ik_flip"]
    (f,) = r["ik_flips_between_moves"]
    assert (f["from"], f["to"], f["joint"], f["tool_source"]) == ("flip-1", "flip-2", 7, "target_xyz")
    assert f["joint_change_deg"] == pytest.approx(170, abs=0.5) and f["tool_move_mm"] < 10
    assert move(r, "flip-2")["ik"]["flip"] is True and move(r, "flip-1")["ik"]["flip"] is False


def test_ik_flip_found_by_fk_without_targets(made, kin, tmp_path):
    p = made["ik_flip"][1]
    lines = []
    for ln in p.read_text().splitlines():
        rec = json.loads(ln)
        if rec["type"] == "event":
            rec["detail"].pop("target_xyz", None)
        lines.append(json.dumps(rec))
    q = tmp_path / "flip_no_targets.jsonl"
    q.write_text("\n".join(lines) + "\n")
    r = bench.jsonable(bench.analyze_session(read_session(q), kin, bench.Config()))
    (f,) = r["ik_flips_between_moves"]
    assert f["tool_source"] == "fk" and f["joint"] == 7 and f["tool_move_mm"] < 10


def test_oscillation_reverses_and_jerks(res):
    o = move(res["oscillation"], "osc-1")["smoothness"]
    s = move(res["smooth"], "smooth-1")["smoothness"]
    assert o["reversals_per_joint"][1] >= 6 and sum(o["reversals_per_joint"]) == o["reversals"]
    assert o["jerk_peak"] > 3 * s["jerk_peak"] and o["jerk_peak_joint"] == 2


@pytest.mark.parametrize("dt", [0.02, 0.00877])  # the logger's nominal 50 Hz and the ~114 Hz seen live
def test_encoder_dither_at_any_frame_rate_is_not_a_reversal(dt, kin, tmp_path):
    """+-1 step of encoder noise on a smooth move: the time-based smoothing keeps reversals at 0 and peak jerk
    within 2x of the noise-free run, at both frame rates."""
    out = {}
    for dither in (0, 1):
        p = synth.smooth(dt=dt, dither=dither).write(tmp_path / f"d{dither}.jsonl")
        out[dither] = bench.jsonable(bench.analyze_session(read_session(p), kin, bench.Config()))["moves"]
    for clean, noisy in zip(out[0], out[1]):
        assert noisy["smoothness"]["reversals"] == 0
        assert noisy["smoothness"]["jerk_peak"] < 2 * clean["smoothness"]["jerk_peak"]
        assert noisy["smoothness"]["arrival_spread_ms"] < 100 and noisy["smoothness"]["progress_spread_max"] < 0.1


def test_success_rate_counts_stalled_and_incomplete(res):
    su = res["stalled"]["summary"]
    assert su["moves"] == 3 and su["reached"] == 1 and su["success_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert su["status"] == {"reached": 1, "stalled": 1, "incomplete": 1}


def test_malformed_lines_are_counted_not_fatal(res):
    r = res["malformed"]
    assert r["bad_lines"] == 7 and r["q_source"] == "mixed"
    ids = [m["id"] for m in r["moves"]]
    assert ids == ["smooth-1", "smooth-2", "orphan"]
    assert move(r, "smooth-1")["smoothness"]["arrival_spread_ms"] < 100  # null q_rad frames filled from steps
    json.dumps(r, allow_nan=False)


# -- tool plumbing -----------------------------------------------------------------------------------------------------

def test_mapped_angles_match_logged_angles(made):
    """q_rad null everywhere: angles rebuilt from steps + meta ranges equal what the logger wrote."""
    s = read_session(made["smooth"][1])
    logged = servo_arrays(s).q.copy()
    for rec in s.servo:
        rec["q_rad"] = None
    sv = servo_arrays(s)
    assert sv.q_source == "mapped"
    assert np.nanmax(np.abs(sv.q - logged)) < 1e-4


def test_step_mapper_matches_elrobot_ik_motor_mapper():
    from elrobot_ik.calibration.mapper import MotorMapper
    from elrobot_ik.kinematics.model import ElrobotModel
    from elrobot_ik.station.arms import MotorSnapshot

    model = ElrobotModel()
    ref = MotorMapper(model.joint_limits)
    ranges = {1: (1037, 3059), 2: (3900, 1800), 3: (900, 3196), 4: (0, 2000), 5: (134, 3962), 6: (1024, 3072),
              7: (114, 3983), 8: (1330, 2766)}  # motor 2 wraps through 0
    ours = StepMapper(ranges, [(lim.lower, lim.upper) for lim in model.joint_limits])
    rng = np.random.default_rng(7)
    for _ in range(200):
        steps = rng.integers(0, 4096, 8)
        got = ours.steps_to_angles(steps)[0]
        want = [ref.steps_to_angle(i, int(steps[i]), MotorSnapshot(i + 1, int(steps[i]), *ranges[i + 1], True, 12.0, True))
                for i in range(8)]
        assert np.allclose(got, want, atol=1e-12)
        q = rng.uniform([lim.lower for lim in model.joint_limits], [lim.upper for lim in model.joint_limits])
        want_s = [ref.angle_to_steps(i, q[i], MotorSnapshot(i + 1, 0, *ranges[i + 1], True, 12.0, True)) for i in range(8)]
        assert ours.angles_to_steps(q)[0].tolist() == want_s
    model.close()


def test_body_clearance_matches_placo_distance_to_table(kin):
    """Where a body is clear of the table, its lowest mesh point equals placo's distance to the table box; where
    the mesh dips below z = 0, placo reports a table contact for some body."""
    from elrobot_ik.kinematics.model import TABLE_FRAME, _body_link

    model = kin.model
    names = [g.name for g in model.robot.collision_model.geometryObjects]
    for q in ([0.0] * 8, list(synth.Q_READY), list(synth.Q_A)):
        h = kin.body.heights(q)
        model.set_angles(q)
        placo = {}
        for d in model.robot.distances():
            a, b = _body_link(names[d.objA]), _body_link(names[d.objB])
            if TABLE_FRAME in (a, b):
                other = b if a == TABLE_FRAME else a
                placo[other] = min(placo.get(other, math.inf), d.min_distance)
        compared = [k for k in h if k in placo]
        assert len(compared) >= 8
        for k in compared:
            assert h[k] == pytest.approx(placo[k], abs=5e-4), k
    low = [0.0, math.radians(10), math.radians(30), 0, 0, 0, 0, 0]  # jaws ~5 mm into the table
    z, link = kin.lowest_body(low)
    assert z < 0 and link.startswith("Gripper_Jaw")
    assert model.collisions(low).table_pairs  # placo agrees something touches the table


def test_cli_writes_json_and_runs_without_fk(made, tmp_path, capsys):
    out = tmp_path / "b.json"
    paths = [str(made[n][1]) for n in ("smooth", "voltage_collapse", "malformed")]
    assert bench.main([*paths, "--json", str(out), "--no-fk"]) == 0
    res = json.loads(out.read_text())
    assert res["offline"] is True and res["fk"] is False
    o = res["overall"]
    assert o["sessions"] == 3 and o["moves"] == 6 and o["reached"] == 5
    assert o["volt_min"] == 9.4 and len(o["collapse_candidates"]) == 2 and o["bad_lines"] == 7
    assert o["tool_z_min_m"] is None  # no FK, no clearance: reported as missing, not zero
    assert "overall" in capsys.readouterr().out
