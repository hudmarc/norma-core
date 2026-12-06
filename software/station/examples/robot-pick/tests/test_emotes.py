"""Second-arm emotes (app/emotes.py, app/emote_runner.py), offline: a fake station bus, no hardware, no station."""
import asyncio
import copy

import pytest

from robot_pick import load_config
from robot_pick.app import emote_runner as R
from robot_pick.app import emotes

SECOND, MAIN = "5B61037142", "5B8E113005"


class FakeBus:
    """The second arm as the runner sees it: motors follow their goals (optionally short = a stall)."""

    def __init__(self, motors=None, mirroring=None, volt=7.6, age_ms=20.0, stall=None, mirroring_after=None,
                 mirroring_error=None):
        self.m = motors or {i: R.Motor(2000 + 10 * i, 2000 + 10 * i, True, volt, "") for i in range(1, 9)}
        self.mir = mirroring or []
        self.age = age_ms
        self.stall = stall or {}  # motor -> it gets stuck this many steps short
        self.mirroring_after = mirroring_after  # goal packs after which mirroring "starts"
        self.mirroring_error = mirroring_error
        self.writes: list = []
        self.t = 0.0

    async def snapshot(self):
        return dict(self.m), self.age

    async def mirrorings(self):
        if self.mirroring_error:
            raise RuntimeError(self.mirroring_error)
        if self.mirroring_after is not None and sum(o[0][0] == "goal" for o in self.writes) >= self.mirroring_after:
            return [(SECOND, [MAIN])]
        return list(self.mir)

    async def send(self, ops):
        self.writes.append(ops)
        for op in ops:
            if op[0] == "goal":
                for i, g in op[1].items():
                    s = self.m[i]
                    short = min(self.stall.get(i, 0), abs(g - s.pos))
                    pos = g - short if g > s.pos else g + short
                    self.m[i] = R.Motor(pos, g, True, s.volt, s.fault)
            elif op[0] == "torque":
                for i in op[1]:
                    self.m[i] = R.Motor(self.m[i].pos, self.m[i].goal, op[2], self.m[i].volt, self.m[i].fault)

    async def sleep(self, s):
        self.t += s

    def clock(self):
        return self.t


def cfg_with(**emote_keys):
    cfg = copy.deepcopy(load_config())
    cfg["emotes"] = {**cfg.get("emotes", {}), **emote_keys}
    return cfg


def spec(names=("nod",), **kw):
    return emotes.build_spec(cfg_with(**kw), list(names))


def run(bus, sp):
    lines = []
    rc = asyncio.run(R.run(bus, sp, log=lines.append))
    return rc, lines


def goal_packs(bus):
    return [ops[0][1] for ops in bus.writes if ops[0][0] == "goal"]


# -- spec ------------------------------------------------------------------------------------------------------

def test_config_block_is_off_by_default_and_builds():
    cfg = load_config()
    assert cfg["emotes"]["enabled"] is False
    for name in ("nod", "shake", "celebrate"):
        sp = emotes.build_spec(cfg, [name])
        assert sp["bus"] == SECOND and sp["main_bus"] == MAIN
        assert all(abs(d) <= 170 for f in sp["keyframes"] for d in f.values())
        assert sp["speed"] <= 300


def test_nod_uses_j4_j6_and_shake_j1():
    assert spec(["nod"])["motors"] == [4, 6]
    assert spec(["shake"])["motors"] == [1]
    assert spec(["nod"])["keyframes"][0] == {6: round(10 * 4096 / 360), 4: round(5 * 4096 / 360)}


def test_two_emotes_share_one_start_with_a_rest_between():
    sp = spec(["nod", "celebrate"])
    assert sp["motors"] == [1, 4, 6, 7]
    assert {} in sp["keyframes"][3:4]  # nod has 3 frames, then back to the start, then celebrate


@pytest.mark.parametrize("kw,err", [
    ({"speed": 400}, "speed"),
    ({"moves": {"nod": [{"wrist_pitch": 16}]}}, "deg"),
    ({"bus": MAIN}, "main arm"),
    ({"joints": {"wrist_pitch": {"id": 6, "sign": 2}}}, "sign"),
])
def test_spec_caps(kw, err):
    with pytest.raises(ValueError, match=err):
        spec(["nod"], **kw)


def test_unknown_emote():
    with pytest.raises(ValueError, match="unknown emote"):
        spec(["dance"])


# -- event / emote never raise, nothing starts when off ------------------------------------------------------------

def test_event_is_a_no_op_when_disabled(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no subprocess when emotes are off")

    monkeypatch.setattr(emotes.subprocess, "Popen", boom)
    assert emotes.event(load_config(), "in_cup") is False
    assert emotes.emote(["nod"], load_config()) is False


@pytest.mark.parametrize("cfg", [{}, {"emotes": "garbage"}, {"emotes": {"enabled": True, "speed": "fast"}},
                                 {"emotes": {"enabled": True, "python": "/nonexistent/python"}}, None])
def test_event_never_raises(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(emotes, "ROOT", tmp_path)
    assert emotes.event(cfg, "in_cup") is False


def test_event_starts_one_detached_runner_and_drops_while_busy(monkeypatch, tmp_path):
    started = []

    class P:
        def __init__(self, cmd, **kw):
            started.append((cmd, kw))

        def poll(self):
            return None  # still running

        def wait(self, timeout=None):
            return 0

    py = tmp_path / "python"
    py.write_text("")
    monkeypatch.setattr(emotes.subprocess, "Popen", P)
    monkeypatch.setattr(emotes, "_state", {"proc": None, "latched": ""})
    cfg = cfg_with(enabled=True, python=str(py), log=str(tmp_path / "e.log"))
    assert emotes.event(cfg, "in_cup") is True
    assert emotes.event(cfg, "missed") is False  # one at a time
    assert len(started) == 1
    cmd, kw = started[0]
    assert cmd[:4] == [str(py), "-I", "-u", str(emotes.RUNNER)] and "--dry-run" not in cmd
    assert kw["start_new_session"] is True and kw["env"]["OMP_NUM_THREADS"] == "2"
    assert '"name": "nod+celebrate"' in cmd[cmd.index("--spec") + 1]


# -- the runner: refuse before any write ----------------------------------------------------------------------------

@pytest.mark.parametrize("mir", [[(SECOND, [MAIN])], [(MAIN, [SECOND])], [("other", [SECOND])], [("other", [MAIN])]])
def test_mirroring_on_either_bus_refuses_without_writing(mir):
    bus = FakeBus(mirroring=mir)
    rc, lines = run(bus, spec())
    assert rc == R.REFUSED and bus.writes == [] and "mirroring" in lines[-1]


def test_unreadable_mirroring_state_refuses():
    bus = FakeBus(mirroring_error="timeout")
    rc, _ = run(bus, spec())
    assert rc == R.REFUSED and bus.writes == []


def test_main_bus_is_refused_even_if_the_spec_names_it():
    sp = spec()
    sp["bus"] = MAIN
    bus = FakeBus()
    assert run(bus, sp)[0] == R.REFUSED and bus.writes == []


def test_a_12v_bus_is_refused():
    bus = FakeBus(volt=12.3)
    assert run(bus, spec())[0] == R.REFUSED and bus.writes == []


@pytest.mark.parametrize("kw", [{"age_ms": 2000.0}, {"age_ms": None}, {"volt": 5.0}])
def test_stale_or_brownout_refuses(kw):
    bus = FakeBus(**kw)
    assert run(bus, spec())[0] == R.REFUSED and bus.writes == []


def test_fault_refuses():
    bus = FakeBus()
    bus.m[6] = R.Motor(2000, 2000, True, 7.6, "status overload")
    assert run(bus, spec())[0] == R.REFUSED and bus.writes == []


def test_near_the_wrap_refuses():
    bus = FakeBus()
    bus.m[6] = R.Motor(4000, 4000, True, 7.6, "")
    assert run(bus, spec())[0] == R.REFUSED and bus.writes == []


def test_torque_on_but_far_from_its_goal_refuses():
    bus = FakeBus()
    bus.m[4] = R.Motor(2000, 2300, True, 7.6, "")
    assert run(bus, spec())[0] == R.REFUSED and bus.writes == []


def test_offsets_over_the_cap_refuse_in_the_runner_too():
    sp = spec()
    sp["keyframes"] = [{6: 300}]
    bus = FakeBus()
    assert run(bus, sp)[0] == R.REFUSED and bus.writes == []
    sp = spec()
    sp["speed"] = 1000
    assert run(bus, sp)[0] == R.REFUSED and bus.writes == []


# -- the runner: write order, caps, back to the start ---------------------------------------------------------------

def test_nod_write_order_caps_and_return():
    bus = FakeBus()
    bus.m[4] = R.Motor(1990, 2000, True, 7.6, "")   # torque on, sagged 10 below its goal: start = the goal
    bus.m[6] = R.Motor(1846, 1700, False, 7.6, "")  # torque OFF, stale goal: start = present, held there first
    rc, _ = run(bus, spec(["nod"]))
    assert rc == R.OK
    w = bus.writes
    assert w[0] == [("goal", {6: 1846})]            # target := present before any torque-on, limp motor only
    assert w[1] == [("torque", [4, 6], True)]
    assert [o[0] for o in w[2]] == ["speed", "accel"]  # own pack, before every goal pack
    assert all(v <= 300 for v in w[2][0][1].values())
    rest = w[2:]
    for k in range(0, len(rest), 2):
        assert [o[0] for o in rest[k]] == ["speed", "accel"] and rest[k + 1][0][0] == "goal"
    start = {4: 2000, 6: 1846}
    goals = goal_packs(bus)[1:]
    assert all(abs(g[m] - start[m]) <= 170 for g in goals for m in g)
    assert goals[-1] == start
    assert set().union(*goals) == {4, 6}            # only the emote motors are ever written


def test_after_a_power_cycle_every_limp_motor_is_held_at_present_before_torque_on():
    # as read live 11:12: torque off, goal 0, speed 0, accel 0 on all 8 motors of the second arm
    pos = {1: 2021, 2: 1014, 3: 2207, 4: 3050, 5: 1921, 6: 2293, 7: 2105, 8: 1384}
    bus = FakeBus(motors={i: R.Motor(p, 0, False, 7.6, "") for i, p in pos.items()})
    rc, _ = run(bus, spec(["nod"]))
    assert rc == R.OK
    assert bus.writes[0] == [("goal", pos)]  # the very first write: target := present, all 8 (none is ever 0)
    assert bus.writes[1] == [("torque", [4, 6], True)]
    assert all(0 not in g.values() for g in goal_packs(bus))
    assert goal_packs(bus)[-1] == {4: 3050, 6: 2293}


def test_stall_holds_where_it_is():
    bus = FakeBus(stall={6: 100})
    rc, lines = run(bus, spec(["nod"]))
    assert rc == R.ABORTED and "stalled" in " ".join(lines)
    last = bus.writes[-1]
    assert last[0][0] == "goal" and last[0][1] == {m: bus.m[m].pos for m in (4, 6)}


def test_a_small_move_that_does_not_start_is_a_stall_not_sag():
    bus = FakeBus(stall={4: 1000})  # J4's 57-step part of the nod never moves (below stall_tol 60 on its own)
    rc, lines = run(bus, spec(["nod"]))
    assert rc == R.ABORTED and "stalled" in " ".join(lines)


def test_sag_within_half_the_move_carries_on():
    bus = FakeBus(stall={6: 40})  # 40 short of a 114-step move: sag on a weak servo
    assert run(bus, spec(["nod"]))[0] == R.OK


def test_a_latch_file_stops_events_before_any_subprocess(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("no subprocess while latched")

    monkeypatch.setattr(emotes.subprocess, "Popen", boom)
    monkeypatch.setattr(emotes, "_state", {"proc": None, "latched": ""})
    latch = tmp_path / "latched"
    latch.write_text("x")
    py = tmp_path / "python"
    py.write_text("")
    cfg = cfg_with(enabled=True, python=str(py), latch=str(latch), log=str(tmp_path / "e.log"))
    assert emotes.event(cfg, "in_cup") is False


def test_mirroring_starting_mid_emote_aborts_and_holds():
    bus = FakeBus(mirroring_after=1)
    rc, _ = run(bus, spec(["shake"]))
    assert rc == R.ABORTED
    assert len(goal_packs(bus)) == 2  # the first keyframe, then only the hold
    assert goal_packs(bus)[-1] == {1: bus.m[1].pos}


def test_runner_lock_drops_a_second_emote(tmp_path):
    lock = str(tmp_path / "l")
    with R.exclusive(lock) as a:
        with R.exclusive(lock) as b:
            assert a is True and b is False


def test_cli_parses_emote(capsys):
    from robot_pick.app import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["emote", "--help"])
    assert e.value.code == 0 and "--real" in capsys.readouterr().out


def test_cli_real_needs_go(monkeypatch, tmp_path, capsys):
    import argparse

    called = []
    monkeypatch.setattr(emotes.subprocess, "call", lambda *a, **k: called.append(a) or 0)
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    py = tmp_path / "python"
    py.write_text("")
    cfg = cfg_with(python=str(py))
    assert emotes.cmd_emote(cfg, argparse.Namespace(name=["nod"], real=True)) == 1 and called == []
    monkeypatch.setattr("builtins.input", lambda *_: "go")
    assert emotes.cmd_emote(cfg, argparse.Namespace(name=["nod"], real=True)) == 0
    assert "--dry-run" not in called[0][0]
    assert emotes.cmd_emote(cfg, argparse.Namespace(name=["nod"], real=False)) == 0
    assert "--dry-run" in called[1][0]
