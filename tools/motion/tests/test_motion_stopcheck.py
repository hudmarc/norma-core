"""stopcheck.py on synthetic telemetry: each stop rule fires on its injected fault, at its time and motor, and
nothing fires on the clean fixtures. Offline: files only (numpy; no placo needed)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stopcheck  # noqa: E402
import synth  # noqa: E402
from tlog import read_session  # noqa: E402


def run(s: synth.Synth, tmp_path, name="x", rules=None):
    return stopcheck.evaluate(read_session(s.write(tmp_path / f"{name}.jsonl")), rules)


def stops(res, rule=None):
    return [v for v in res["violations"] if v["severity"] == "stop" and (rule is None or v["rule"] == rule)]


@pytest.mark.parametrize("name", ["smooth", "stalled", "ik_flip", "no_events", "oscillation"])
def test_clean_fixtures_have_no_violations(name, tmp_path):
    res = run(synth.SCENARIOS[name](), tmp_path, name)
    assert res["violations"] == [] and res["stops"] == 0 and res["first_stop"] is None


def test_malformed_file_is_evaluated(tmp_path):
    res = stopcheck.evaluate(read_session(synth.write_malformed(tmp_path / "m.jsonl")))
    assert res["bad_lines"] == 7 and res["stops"] == 0


def test_unsynchronized_move_trips_path_tracking_only(tmp_path):
    res = run(synth.unsync(), tmp_path)
    assert res["by_rule"] == {"tracking": 1}
    (v,) = stops(res)
    assert v["motor"] == 1 and v["value"] > 5.0 and v["duration_ms"] >= 200 and v["move"] == "unsync-1"
    assert v["detail"].startswith("path:")


def test_voltage_dip_collapse(tmp_path):
    s = synth.voltage_collapse()
    res = run(s, tmp_path)
    volt = stops(res, "voltage")
    assert sorted(v["motor"] for v in volt) == list(range(1, 9))
    assert all(v["t_start"] == pytest.approx(s.dip_t) and v["value"] == 9.4 and v["frames"] == 15 for v in volt)
    assert sorted(v["motor"] for v in stops(res, "status")) == list(range(1, 9))
    assert all("voltage" in v["detail"] for v in stops(res, "status"))
    tq = stops(res, "torque_off")
    assert sorted(v["motor"] for v in tq) == [2, 3] and all(v["t_start"] == pytest.approx(s.dip_t) for v in tq)
    assert all(v["sag_deg_1s"] > 5 for v in tq)
    # the limp joints are not blamed on tracking, and their sag does not drag the healthy joints' reference
    assert stops(res, "tracking") == []
    assert res["first_stop"]["t_start"] == pytest.approx(s.dip_t)


def test_single_frame_voltage_dip_is_info_not_stop(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.volt[4] = 9.9
    s.frame()
    s.volt[4] = 12.4
    s.hold(0.2)
    res = run(s, tmp_path)
    (v,) = res["violations"]
    assert (v["rule"], v["motor"], v["severity"], v["frames"]) == ("voltage", 5, "info", 1)
    assert res["stops"] == 0
    res2 = run(s, tmp_path, "y", stopcheck.Rules(volt_frames=1))
    assert res2["by_rule"] == {"voltage": 1}


def test_overload_then_collapse_in_order(tmp_path):
    s = synth.overload()
    res = run(s, tmp_path)
    assert res["by_rule"] == {"status": 1, "tracking": 1, "torque_off": 1}
    st, tr, tq = stops(res, "status")[0], stops(res, "tracking")[0], stops(res, "torque_off")[0]
    assert st["motor"] == tr["motor"] == tq["motor"] == 3
    assert st["t_start"] == pytest.approx(s.overload_t) and "overload" in st["detail"]
    assert tq["t_start"] == pytest.approx(s.torque_off_t)
    assert st["t_start"] < tr["t_start"] < tq["t_start"]
    assert tr["detail"].startswith("hold:") and tr["duration_ms"] >= 200


def test_frame_gap_and_consecutive_failed_reads(tmp_path):
    s = synth.frame_gap()
    res = run(s, tmp_path)
    comm = stops(res, "comm")
    gap = next(v for v in comm if v["motor"] is None)
    assert gap["t_start"] == pytest.approx(s.gap_start_t) and gap["duration_ms"] == pytest.approx(270, abs=1)
    m5 = next(v for v in comm if v["motor"] == 5)
    assert m5["frames"] == 3 and "SEK_TIMEOUT" in m5["value"] and m5["t_start"] == pytest.approx(s.err_t)
    m6 = next(v for v in comm if v["motor"] == 6)
    assert m6["frames"] == 2 and m6["t_start"] == pytest.approx(s.trunc_t)
    assert len(comm) == 3 and res["by_rule"] == {"comm": 3}


def test_one_failed_read_is_not_a_stop(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.err[1] = "SEK_TIMEOUT"
    s.frame()
    s.err[1] = None
    s.hold(0.2)
    assert run(s, tmp_path)["stops"] == 0


def test_station_error_record_is_a_comm_stop(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.comm("station_error", detail="bus write failed")
    s.hold(0.2)
    (v,) = stops(run(s, tmp_path))
    assert v["rule"] == "comm" and "station_error" in v["detail"]


def test_commanded_release_is_info_only(tmp_path):
    s = synth.commanded_release()
    res = run(s, tmp_path)
    assert res["stops"] == 0
    assert sorted(v["motor"] for v in res["violations"] if v["rule"] == "torque_off") == list(range(1, 9))
    assert all(v["severity"] == "info" and "commanded" in v["detail"] for v in res["violations"])


def test_torque_off_command_long_before_the_drop_does_not_excuse_it(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.cmd(0x28, {2: 0})  # a torque-off for motor 2 ...
    s.hold(1.5)
    s.torque[1] = 0  # ... 1.5 s before motor 2 actually drops
    s.hold(0.3)
    assert [v["motor"] for v in stops(run(s, tmp_path), "torque_off")] == [2]


def test_torque_off_command_for_another_motor_does_not_excuse_it(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.cmd(0x28, {8: 0})
    s.torque[1] = 0
    s.torque[7] = 0
    s.hold(0.3)
    assert [v["motor"] for v in stops(run(s, tmp_path), "torque_off")] == [2]


def test_torque_off_on_another_bus_does_not_excuse_a_follower_drop(tmp_path):
    """The logger records the whole station queue: a leader arm's torque-off must not mark a follower collapse
    as commanded."""
    s = synth.Synth()
    s.hold(0.2)
    s.cmd(0x28, {i: 0 for i in range(1, 9)}, bus="LEADER0001")
    s.torque[2] = 0
    s.hold(0.3)
    res = run(s, tmp_path)
    assert [(v["rule"], v["motor"]) for v in stops(res)] == [("torque_off", 3)]
    assert read_session(tmp_path / "x.jsonl").cmd_other_bus == 1


def test_goal_write_on_another_bus_is_not_a_readback_stop(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.cmd(0x2A, {i: 100 for i in range(1, 9)}, bus="LEADER0001")
    s.hold(1.0)
    assert run(s, tmp_path)["violations"] == []


def test_temperature(tmp_path):
    s = synth.Synth()
    s.hold(0.2)
    s.temp[5] = 62
    s.hold(0.1)
    s.temp[5] = 58
    s.hold(0.1)
    (v,) = stops(run(s, tmp_path))
    assert (v["rule"], v["motor"], v["value"], v["frames"]) == ("temperature", 6, 62.0, 5)


def test_gripper_squeeze_is_not_a_tracking_stop(tmp_path):
    """A grasp: the jaws stop on an object and the gripper holds 60 steps (~5.3 deg) of squeeze, by design."""
    s = synth.Synth()
    s.hold(0.2)
    s.goal[7] = int(s.steps[7]) - 60
    s.hold(1.0)
    assert run(s, tmp_path)["stops"] == 0
    res = run(s, tmp_path, "y", stopcheck.Rules(track_gripper=1))
    assert [(v["rule"], v["motor"]) for v in stops(res)] == [("tracking", 8)]


def test_blocked_joint_is_a_hold_tracking_stop(tmp_path):
    """FAULTS.md 8: a joint stopped 80 steps (7 deg) short of its goal with torque on, not moving."""
    s = synth.Synth()
    s.hold(0.2)
    s.goal[1] = int(s.steps[1]) + 80
    s.hold(0.5)
    (v,) = stops(run(s, tmp_path))
    assert (v["rule"], v["motor"]) == ("tracking", 2) and v["detail"].startswith("hold:") and v["duration_ms"] >= 200


def test_goal_write_not_taken_is_a_readback_stop(tmp_path):
    s = synth.readback()
    res = run(s, tmp_path)
    (v,) = stops(res)
    assert (v["rule"], v["motor"], v["value"], v["commanded"]) == ("readback", 4, s.readback_old, s.readback_old + 200)


def test_torque_on_never_taken_is_a_readback_stop(tmp_path):
    s = synth.Synth(torque=0)
    s.hold(0.2)
    s.cmd(0x28, {3: 1})  # torque on for motor 3, which never reads on
    s.hold(0.6)
    (v,) = stops(run(s, tmp_path))
    assert v["rule"] == "readback" and v["motor"] == 3 and "torque" in v["detail"]


def test_around_prints_the_window_by_relative_or_absolute_time(tmp_path):
    s = synth.voltage_collapse()
    sess = read_session(s.write(tmp_path / "v.jsonl"))
    rel, ab = [], []
    stopcheck.around(sess, s.dip_t - sess.t0, 0.1, [2, 3], out=rel.append)
    stopcheck.around(sess, s.dip_t, 0.1, [2, 3], out=ab.append)
    assert rel == ab
    text = "\n".join(rel)
    assert "9.4V" in text and "T0" in text and "m1 " not in text  # only the requested motors
    assert 10 <= sum(ln.lstrip().startswith("t+") for ln in rel) <= 11  # +-0.1 s at 50 Hz (edges are float-rounded)
    near_start = []
    stopcheck.around(sess, sess.t0 + 0.4, 0.1, None, out=near_start.append)  # cmd records land ~60 ms after the send
    assert any("EVENT move_start" in ln for ln in near_start) and any("cmd   sync_write goal" in ln for ln in near_start)


def test_cli_exit_status_and_json(tmp_path, capsys):
    clean = synth.smooth().write(tmp_path / "clean.jsonl")
    bad = synth.overload().write(tmp_path / "bad.jsonl")
    assert stopcheck.main([str(clean)]) == 0
    out = tmp_path / "s.json"
    assert stopcheck.main([str(clean), str(bad), "--json", str(out)]) == 1
    data = json.loads(out.read_text())
    assert data["offline"] is True and [x["stops"] for x in data["sessions"]] == [0, 3]
    assert "first stop" in capsys.readouterr().out
