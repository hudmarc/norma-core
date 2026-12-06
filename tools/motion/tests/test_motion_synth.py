"""The synthetic telemetry generator itself: deterministic, profile-correct, format-correct (offline)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import synth  # noqa: E402
from tlog import pair_moves, read_session  # noqa: E402


@pytest.mark.parametrize("d,v,a", [(1000, 600, 3000), (50, 600, 3000), (-700, 300, 1000)])
def test_trapezoid_reaches_the_goal_in_its_duration(d, v, a):
    T = synth.profile_duration(d, v, a)
    x, sp, moving = synth.trapezoid(T + 1e-9, d, v, a)
    assert x == pytest.approx(d) and sp == 0 and not moving
    ts = np.linspace(0, T, 200)
    xs = np.array([synth.trapezoid(t, d, v, a)[0] for t in ts])
    assert np.all(np.diff(xs) * math.copysign(1, d) >= -1e-9)  # monotonic
    assert max(abs(synth.trapezoid(t, d, v, a)[1]) for t in ts) <= v + 1e-9


def test_scenarios_are_deterministic_and_valid_jsonl(tmp_path):
    for name, fn in synth.SCENARIOS.items():
        a = fn().write(tmp_path / f"{name}_a.jsonl").read_text()
        b = fn().write(tmp_path / f"{name}_b.jsonl").read_text()
        assert a == b, name
        recs = [json.loads(ln) for ln in a.splitlines()]
        assert recs[0]["type"] == "meta" and recs[0]["v"] == 1
        assert all(isinstance(r["t"], float) for r in recs)
        servo = [r for r in recs if r["type"] == "servo"]
        assert servo and all(len(r["m"]) == 8 for r in servo)
        assert all(0 <= m["pos"] <= 4095 for r in servo for m in r["m"] if "pos" in m)


def test_sync_move_lands_on_the_goal_and_events_pair(tmp_path):
    s = synth.smooth()
    sess = read_session(s.write(tmp_path / "s.jsonl"))
    moves = pair_moves(sess.event)
    assert [m.id for m in moves] == ["smooth-1", "smooth-2"] and all(m.status == "reached" for m in moves)
    assert np.abs(np.array(moves[-1].end["final_err_rad"])).max() < math.radians(0.1)
    goal_cmds = [r for r in sess.cmd if r["address"] == 0x2A]
    assert len(goal_cmds) == 2 and all(set(r["motors"]) == {str(i) for i in range(1, 9)} for r in goal_cmds)
    # cmd records lag the move start, as the logger's 100 ms poll does
    assert all(c["t"] > m.t_start for c, m in zip(goal_cmds, moves))
