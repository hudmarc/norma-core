"""app/voice.py: offline, with fake engines (no audio, no arm)."""
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from robot_pick import ROOT
from robot_pick.app import voice


@pytest.fixture(autouse=True)
def fresh_task_state():
    voice._TASK.clear()
    voice._ONCE.clear()
    yield
    voice._TASK.clear()
    voice._ONCE.clear()


class Fake:
    def __init__(self, delay=0.0, fail=False):
        self.delay, self.fail, self.said = delay, fail, []
        self.started = threading.Event()

    def speak(self, text):
        self.started.set()
        time.sleep(self.delay)
        if self.fail:
            raise OSError("no audio device")
        self.said.append(text)


def speaker(engines, **vc):
    return voice.Speaker({"enabled": True, **vc}, engines)


def test_say_returns_at_once_while_the_engine_is_slow():
    eng = Fake(delay=0.3)
    sp = speaker([eng])
    t = time.monotonic()
    for i in range(3):
        sp.say(f"phrase {i}")
    assert time.monotonic() - t < 0.05
    assert sp.drain(3.0)
    assert eng.said  # spoken in the background


def test_backlog_drops_the_oldest_narration_and_keeps_warnings():
    eng = Fake(delay=0.2)
    sp = speaker([eng], max_queue=2)
    sp.say("first")
    assert eng.started.wait(1.0)  # "first" is being spoken; the rest queue up behind it
    sp.say("warning one", "warn")
    for i in range(5):
        sp.say(f"info {i}")
    assert sp.drain(3.0)
    assert eng.said[0] == "first"
    assert "warning one" in eng.said and "info 4" in eng.said
    assert "info 0" not in eng.said and len(eng.said) <= 3


def test_stale_narration_is_skipped_but_warnings_are_not():
    eng = Fake(delay=0.3)
    sp = speaker([eng], stale_s=0.1)
    sp.say("busy")
    assert eng.started.wait(1.0)
    sp.say("late info")
    sp.say("late warning", "warn")
    assert sp.drain(3.0)
    assert eng.said == ["busy", "late warning"]


def test_repeats_are_skipped():
    eng = Fake()
    sp = speaker([eng], repeat_s=5.0)
    for _ in range(4):
        sp.say("I can't find the cup, scanning.")
    assert sp.drain(2.0)
    assert eng.said == ["I can't find the cup, scanning."]


def test_engine_failures_are_swallowed_logged_once_and_fall_back(capsys):
    bad, good = Fake(fail=True), Fake()
    sp = speaker([bad, good])
    sp.say("one")
    sp.say("two")
    assert sp.drain(2.0)
    assert good.said == ["one", "two"]
    err = capsys.readouterr().err
    assert err.count("Fake failed") == 1


def test_everything_failing_is_silent_and_the_thread_survives():
    def boom():
        raise RuntimeError("no engines at all")

    sp = speaker(boom)
    sp.say("hello")
    assert sp.drain(2.0)
    sp2 = speaker([Fake(fail=True)])
    sp2.say("a")
    sp2.say("b")
    assert sp2.drain(2.0)
    assert sp2._thread.is_alive()


def test_disabled_says_nothing():
    eng = Fake()
    sp = voice.Speaker({"enabled": False}, [eng])
    sp.say("hello")
    assert sp.drain(1.0) and eng.said == []
    sp = voice.Speaker({"engine": "off"}, [eng])
    sp.say("hello")
    assert eng.said == []


def test_module_speaker_is_silent_under_pytest():
    voice._SPEAKER = None
    try:
        assert not voice.get().enabled  # the existing tests call scene functions: they must not talk
    finally:
        voice._SPEAKER = None


def test_event_never_raises():
    eng = Fake()
    voice.configure({"voice": {"enabled": True}}, engines=[eng])
    try:
        voice.event("no such event")
        voice.event("container_moved", cm="not a number")
        voice.event("task_done", items=None, left=lambda: 1 / 0)  # a fragile argument: evaluated (and caught) here
        voice.event("stopped", reason=None)
        voice.say(None)
        voice.event("picked")
        assert voice.drain(2.0)
        assert eng.said == ["Nothing safe from here.", "Got it."]  # a stop with no reason still says so
    finally:
        voice._SPEAKER = None
        voice._TASK.clear()


def p(name, **kw):
    return voice.phrase(name, **kw)[0]


def test_task_phrases_and_retry_wording():
    voice._TASK.clear()
    assert p("task_start", items=["blueberry", "strawberry", "red currant"], tries=2) == \
        "Starting: blueberry, strawberry and red currant."
    assert p("picking", item="strawberry") == "Picking the strawberry."
    assert p("missed", item="strawberry") == "Missed it. I'll try again."
    assert p("picking", item="strawberry") == "Trying the strawberry again."
    assert p("missed", item="strawberry", dropped=True) == "I dropped it."  # no tries left
    for it in ("blueberry", "strawberry", "red currant"):
        p("in_container", item=it, container="cup")
    assert p("task_done", items=["blueberry", "strawberry", "red currant"], left=[]) == "All three are in the cup."
    assert p("missed", item="strawberry") == "Missed it."  # plain pick (no task): no promise to retry


def test_summary_counts():
    items = ["blueberry", "strawberry", "red currant"]
    assert p("task_done", items=items, left=["strawberry"], released=items) == \
        "Two of three are in the cup. The strawberry is still on the table."
    assert p("task_done", items=items, left=items, released=[]).startswith("None made it into the cup.")
    assert p("task_done", items=["strawberry"], left=[], released=["strawberry"]) == "The strawberry is in the cup."
    assert p("task_done", items=items[:2], left=[], released=items) == "Both are in the cup."
    assert p("task_done", items=items, left=None) == "Task finished."  # simulated: not checked


def test_summary_counts_only_what_was_released_into_the_cup():
    items = ["blueberry", "strawberry", "red currant"]
    # the check does not see the currant (rolled out of view, never found): it was never released into the cup
    assert p("task_done", items=items, left=[], released=["blueberry", "strawberry"]) == \
        "Two of three are in the cup. I'm not sure about the red currant."
    voice._TASK.clear()
    p("task_start", items=items, tries=1)
    p("in_container", item="blueberry", container="cup")
    assert p("task_done", items=items, left=["strawberry"]) == \
        "One of three is in the cup. The strawberry is still on the table. I'm not sure about the red currant."


def test_dropping_is_said_once_per_pick_and_the_cup_offset_in_words():
    voice._TASK.clear()
    assert p("picking", item="strawberry") == "Picking the strawberry."
    assert p("dropping", container="cup") == "Dropping it into the cup."
    assert voice.phrase("dropping", container="cup") is None  # the re-aimed release plans it again: not twice
    assert p("container_off", cm=2.6) == "The cup is three centimetres off, adjusting."
    assert p("picking", item="blueberry") == "Picking the blueberry."
    assert p("dropping", container="cup") == "Dropping it into the cup."


def test_a_playback_failure_is_not_replayed_by_the_fallback():
    class Player:
        def speak(self, text):
            raise voice.PlaybackError("afplay: interrupted")

    good = Fake()
    sp = speaker([Player(), good])
    sp.say("hello")
    assert sp.drain(2.0)
    assert good.said == []


def test_task_stopped_names_the_container():
    assert p("task_stopped", container="cup", reason="the cup at (20, 5) cannot be reached for a release from any "
             "checked posture: no checked posture puts the jaws over the rim") == "Task stopped. The cup is out of reach."
    assert p("task_stopped", reason="could not get to the look pose") == "Task stopped. I can't get to the look pose."


def test_container_phrases():
    assert p("container_moved", cm=3.2) == "The cup moved three centimetres, adjusting."
    assert p("container_moved", cm=0.8) == "The cup moved, adjusting."
    assert p("container_lost") == "I can't find the cup, scanning."
    assert p("dropping", container="cup") == "Dropping it into the cup."
    assert p("in_container", container="cup") == "It's in the cup."


@pytest.mark.parametrize("reason, expected", [
    ("no safe way to pick it from here: travel 7.5 cm, jaws -84 deg: hover: arm API refused: unreachable | "
     "travel 6.5 cm, jaws -84 deg: grasp: target x = 55.0 cm outside the workspace box [-52, 52] cm",
     "The strawberry is out of reach."),
    ("no safe way to pick it from here: travel 7.5 cm, jaws -84 deg: lift: the gripper would touch the container "
     "at (20.0, 5.0) cm | travel 6.5 cm, jaws 96 deg: hover: the gripper would touch the container at (20.0, 5.0) cm | "
     "tilt 15 deg, jaws 96 deg: unreachable", "Too close to the cup."),
    ("no safe way to pick it from here: above it: the gripper would touch the blueberry at (15.0, 2.0) cm",
     "Something is in the way of the strawberry."),
    ("target 61.0 cm from the work-area centre, outside the sphere", "The strawberry is out of reach."),
    ("joint 6 goal 99.0 deg within 5 deg of its limit", "The strawberry is out of reach."),
    ("no 'strawberry' located (see the live view)", "I can't see the strawberry."),
    ("something nobody planned for", "Nothing safe from here."),
    ("", "Nothing safe from here."),
    ("stalled ['joint 2 only 40 % of the way']", "The arm got stuck."),
    ("held ['joint 3 only 60 % of the way to waypoint 2 after 4.0 s']", "The arm got stuck."),
    ("motor_fault ", "The arm got stuck."),
    ("cancelled ", "Stopped."),
    ("blocked ['the container is not where it was and a scan did not find it']", "I can't find the cup."),
])
def test_problem_in_plain_words(reason, expected):
    assert voice.problem(reason, "strawberry", "cup") == expected


def test_queued_summary_is_spoken_before_the_process_exits(tmp_path):
    out = tmp_path / "said.txt"
    script = textwrap.dedent(f"""
        import time
        from robot_pick.app import voice

        class Slow:
            def speak(self, text):
                time.sleep(0.3)
                with open({str(out)!r}, "a") as f:
                    f.write(text + "\\n")

        voice.configure({{"voice": {{"enabled": True}}}}, engines=[Slow()])
        voice.event("task_done", items=["strawberry"], left=[], released=["strawberry"])
    """)
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTEST_CURRENT_TEST"}
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, check=True, timeout=180)  # (paused while the real arm moves)
    assert out.read_text().strip() == "The strawberry is in the cup."
