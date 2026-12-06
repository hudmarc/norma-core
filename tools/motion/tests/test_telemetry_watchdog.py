"""Offline tests of the stop rules in tools/motion/telemetry_logger.py (no station, no arm)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from telemetry_logger import Rules, Watchdog, decode_commands  # noqa: E402
from elrobot_ik.station.commands import goal_command, pack_commands, torque_command  # noqa: E402


_stamp = [0]


def motor(i, volt=12.4, temp=30, status=0, torque=1, err=None, stamp=None):
    return {"id": i, "pos": 2048, "goal": 2048, "speed": 0, "load": 0, "current": 0, "volt": volt, "temp": temp,
            "status": status, "torque": torque, "moving": 0, "stamp_ns": stamp, "err": err}


def frame(over=None, repeat=False):
    """One new sample of every motor (repeat=True: the same samples again, as a newer bus frame can carry)."""
    if not repeat:
        _stamp[0] += 1
    over = over or {}
    return [motor(i, **{"stamp": _stamp[0], **over.get(i, {})}) for i in range(1, 9)]


def rules_hit(v):
    return sorted((x["rule"], x["motor"]) for x in v)


def test_healthy_frames_trip_nothing():
    wd = Watchdog()
    for k in range(50):
        assert wd.feed(frame(), k * 0.02) == []


def test_voltage_needs_three_consecutive_distinct_samples_and_latches():
    wd = Watchdog()
    low = {3: {"volt": 9.9}}
    assert wd.feed(frame(low), 0.00) == []                       # isolated outlier: no stop
    assert wd.feed(frame(), 0.02) == []
    assert wd.feed(frame(low), 0.04) == [] and wd.feed(frame(low), 0.06) == []
    assert wd.feed(frame(low, repeat=True), 0.07) == []          # the same sample again does not count
    assert rules_hit(wd.feed(frame(low), 0.08)) == [("voltage", 3)]
    assert wd.feed(frame(low), 0.10) == []                       # latched: reported once
    assert wd.feed(frame(), 0.12) == []                          # clears
    for k in range(2):
        assert wd.feed(frame(low), 0.14 + k * 0.02) == []
    assert rules_hit(wd.feed(frame(low), 0.18)) == [("voltage", 3)]


def test_isolated_temperature_and_voltage_outliers_like_the_baseline_never_stop():
    wd = Watchdog()
    for k in range(300):
        over = {8: {"temp": 73}} if k % 37 == 0 else {7: {"volt": 9.5}} if k % 41 == 0 else {}
        assert wd.feed(frame(over), k * 0.02) == []


def test_zero_volt_is_not_a_brownout_but_heat_and_status_are_stops():
    wd = Watchdog()
    for k in range(5):
        assert wd.feed(frame({1: {"volt": 0.0}}), k * 0.02) == []
    hot = {2: {"temp": 61}}
    assert wd.feed(frame(hot), 0.2) == [] and wd.feed(frame(hot), 0.22) == []
    assert rules_hit(wd.feed(frame(hot), 0.24)) == [("temperature", 2)]
    ovl = {4: {"status": 0x20}}
    wd.feed(frame(ovl), 0.3), wd.feed(frame(ovl), 0.32)
    assert rules_hit(wd.feed(frame(ovl), 0.34)) == [("status", 4)]


def test_torque_drop_without_command_is_a_collapse_but_commanded_off_is_not():
    wd = Watchdog()
    wd.feed(frame(), 0.0)
    off = {2: {"torque": 0}}
    for k in range(1, 50):  # judged only after 1 s (the command may be logged up to ~100 ms after the drop)
        assert wd.feed(frame(off), 0.02 * k) == []
    hits = [h for k in range(50, 60) for h in wd.feed(frame(off), 0.02 * k)]
    assert rules_hit(hits) == [("torque_off", 2)]
    wd3 = Watchdog()  # the command noted AFTER the drop (the 05:37 race): not a collapse
    wd3.feed(frame(), 0.0)
    wd3.feed(frame(off), 0.02)
    for rec in decode_commands(pack_commands([torque_command("5B8E113005", [2], False)])):
        wd3.note_command(rec, 0.12)
    assert all(wd3.feed(frame(off), 0.02 * k) == [] for k in range(2, 120))
    wd2 = Watchdog()
    wd2.feed(frame(), 0.0)
    for rec in decode_commands(pack_commands([torque_command("5B8E113005", [2], False)])):
        wd2.note_command(rec, 0.01)
    for k in range(5):
        assert wd2.feed(frame(off), 0.02 + k * 0.02) == []


def test_station_error_and_gap_rule():
    wd = Watchdog(Rules(gap_ms=100))
    err = {5: {"err": "Timeout"}}
    assert wd.feed(frame(err), 0.0) == [] and wd.feed(frame(err), 0.02) == []
    assert rules_hit(wd.feed(frame(err), 0.04)) == [("comm", 5)]
    assert wd.gap(80) == []
    assert [x["rule"] for x in wd.gap(140)] == ["comm"]
    assert wd.gap(200) == []          # latched
    assert wd.gap(0) == []            # frame arrived: cleared
    assert [x["rule"] for x in wd.gap(150)] == ["comm"]


def test_decode_goal_and_torque_commands():
    recs = decode_commands(pack_commands([torque_command("B", [1, 2], True), goal_command("B", {1: 2000, 8: 3000})]))
    assert recs[0]["kind"] == "sync_write" and recs[0]["address"] == 0x28 and recs[0]["motors"] == {"1": 1, "2": 1}
    assert recs[1]["address"] == 0x2A and recs[1]["motors"] == {"1": 2000, "8": 3000}
