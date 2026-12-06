"""Spoken status for the pick demo (operator 2026-12-06: "a voice that speaks to us if something is wrong ... or
what it's doing. Smooth, human-like, locally hosted").

    from robot_pick.app import voice
    voice.say("Scanning the table")                   # queue a phrase; returns at once
    voice.event("picking", item="strawberry")         # a pipeline event -> a short natural phrase (PHRASES below)

One background thread synthesizes and plays the queued phrases, so the arm never waits for speech. When the queue
backs up, the oldest narration ("info") is dropped first and narration older than `stale_s` is skipped (late
narration is worse than none); warnings and the summary are kept. Nothing here raises: every failure is
swallowed and printed once.

Engines, best first (config `voice.engine: auto`), all local:
  piper  neural TTS (piper-tts, an ONNX voice in models/piper/, CPU, 1 thread, ~0.1-0.3 s per phrase)
  say    macOS `say` (config voice.say_voice)
Audio is played with `afplay` at config voice.volume; synthesized phrases are cached in data/voice_cache/.

Silent under pytest, with `voice.enabled: false`, or with the environment variable ROBOT_PICK_VOICE=0.
Try it:  python -m robot_pick.app.voice "The strawberry is out of reach"
"""
from __future__ import annotations

import atexit
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULTS = {
    "enabled": True,
    "engine": "auto",                    # auto (piper, else say) | piper | say | off
    "piper_voice": "en_US-lessac-medium",  # <piper_dir>/<name>.onnx (+ .onnx.json)
    "piper_dir": "models/piper",         # relative to robot-pick/, or absolute
    "say_voice": "Samantha",
    "rate": 1.0,                         # speaking speed: 1.0 = the voice's own pace
    "volume": 0.5,                       # afplay volume, 0..1
    "threads": 1,                        # ONNX Runtime threads for piper: keep the CPU for the arm
    "max_queue": 3,                      # phrases waiting; more -> the oldest narration is dropped
    "stale_s": 6.0,                      # narration not started within this many seconds is skipped
    "repeat_s": 4.0,                     # the same phrase again within this many seconds is skipped
    "cache_dir": "data/voice_cache",
    "exit_wait_s": 6.0,                  # at interpreter exit, wait this long for queued phrases (the summary)
}

_WARNED: set = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        try:
            print(f"voice: {msg}", file=sys.stderr, flush=True)
        except Exception:
            pass


def _path(p: str | os.PathLike) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------- engines: speak(text) plays it, or raises

class PlaybackError(RuntimeError):
    """The audio was made but playing it failed (interrupted, no device): no point in another engine."""


class _CachedEngine:
    """Synthesize to a file (cached by text), play it with afplay."""
    suffix = ".wav"
    key = "engine"

    def __init__(self, volume: float, cache_dir: Path | None):
        self.volume = max(0.0, min(1.0, float(volume)))
        self.cache_dir = cache_dir
        self.player = shutil.which("afplay")
        if self.player is None:
            raise RuntimeError("no afplay on this system")

    def synth(self, text: str, path: Path) -> None:
        raise NotImplementedError

    def file_for(self, text: str) -> Path:
        h = hashlib.sha1(f"{self.key}|{text}".encode()).hexdigest()[:16]
        d = self.cache_dir or Path(os.environ.get("TMPDIR", "/tmp")) / "robot_pick_voice"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{self.key.split('|')[0]}-{h}{self.suffix}"
        if not f.is_file() or f.stat().st_size < 100:
            tmp = f.with_name(f".{f.name}.{os.getpid()}.{threading.get_ident()}{self.suffix}")
            self.synth(text, tmp)
            tmp.replace(f)
        return f

    def speak(self, text: str) -> None:
        f = self.file_for(text)
        try:
            subprocess.run([self.player, "-v", f"{self.volume:.2f}", str(f)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=30, check=True)
        except Exception as e:
            raise PlaybackError(f"afplay: {type(e).__name__}: {e}") from e


class PiperEngine(_CachedEngine):
    """Piper neural TTS in-process: one ONNX Runtime thread, no spinning thread pool."""

    def __init__(self, model: Path, *, rate: float = 1.0, volume: float = 0.5, threads: int = 1,
                 cache_dir: Path | None = None):
        super().__init__(volume, cache_dir)
        if not model.is_file():
            raise FileNotFoundError(f"no piper voice at {model} (python -m piper.download_voices --data-dir "
                                    f"{model.parent} {model.name.removesuffix('.onnx')})")
        import onnxruntime as ort
        from piper_tts import PiperConfig, PiperVoice, SynthesisConfig

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
        conf = PiperConfig.from_dict(json.loads(Path(f"{model}.json").read_text()))
        self.voice = PiperVoice(session=sess, config=conf)
        self.syn = SynthesisConfig(length_scale=(1.0 / rate) if rate and rate != 1.0 else None)
        self.key = f"{model.name.removesuffix('.onnx')}|{rate}"

    def synth(self, text: str, path: Path) -> None:
        import wave

        with wave.open(str(path), "wb") as w:
            self.voice.synthesize_wav(text, w, syn_config=self.syn)


class SayEngine(_CachedEngine):
    """macOS `say` (a compact voice unless a Premium/Enhanced one is installed)."""
    suffix = ".aiff"

    def __init__(self, voice: str = "Samantha", *, rate: float = 1.0, volume: float = 0.5,
                 cache_dir: Path | None = None):
        super().__init__(volume, cache_dir)
        self.say = shutil.which("say")
        if self.say is None:
            raise RuntimeError("no `say` on this system")
        import re

        names = subprocess.run([self.say, "-v", "?"], capture_output=True, text=True, timeout=10).stdout
        installed = {m.group(1) for m in re.finditer(r"^(.+?)\s+[a-z]{2,3}_[A-Za-z0-9]+\s+#", names, re.M)}
        self.voice = voice if voice in installed else None
        if voice and self.voice is None:
            _warn_once(f"say-voice-{voice}", f"macOS voice {voice!r} is not installed: using the system voice")
        self.wpm = int(round(185 * (rate or 1.0)))
        self.key = f"say-{(self.voice or 'default').replace(' ', '_')}|{self.wpm}"

    def synth(self, text: str, path: Path) -> None:
        cmd = [self.say, "-r", str(self.wpm), "-o", str(path)] + (["-v", self.voice] if self.voice else []) + ["--", text]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=True)


class _Fallback:
    """An engine built on its first use (the `say` fallback costs ~0.7 s to set up: only when piper fails)."""

    def __init__(self, factory):
        self.factory, self.engine = factory, None

    def speak(self, text: str) -> None:
        if self.engine is None:
            self.engine = self.factory()
        self.engine.speak(text)


def build_engines(vc: dict) -> list:
    """The engine chain for a voice config: [piper, say] for auto, one of them, or [] (silent)."""
    names = {"auto": ["piper", "say"], "piper": ["piper", "say"], "say": ["say"]}.get(str(vc.get("engine", "auto")), [])
    cache = _path(vc["cache_dir"]) if vc.get("cache_dir") else None

    def say_engine():
        return SayEngine(vc["say_voice"], rate=vc["rate"], volume=vc["volume"], cache_dir=cache)

    out = []
    for n in names:
        try:
            if n == "piper":
                out.append(PiperEngine(_path(vc["piper_dir"]) / f"{vc['piper_voice']}.onnx", rate=vc["rate"],
                                       volume=vc["volume"], threads=vc["threads"], cache_dir=cache))
            else:
                out.append(_Fallback(say_engine) if out else say_engine())
        except Exception as e:  # not installed, no voice file...: the next engine
            _warn_once(f"load-{n}", f"{n} unavailable ({type(e).__name__}: {e})")
    return out


def _lower_priority() -> None:
    """macOS: run this thread (synthesis + afplay launches) at utility QoS, below the arm's threads."""
    try:
        if sys.platform == "darwin":
            import ctypes

            ctypes.CDLL("/usr/lib/libSystem.dylib").pthread_set_qos_class_self_np(0x11, 0)  # QOS_CLASS_UTILITY
    except Exception:
        pass


# ---------------------------------------------------------------- the speaker

class Speaker:
    """A phrase queue and one background thread. `engines` is a list of objects with speak(text) (tried in
    order; a failing one hands the phrase to the next), or a callable returning that list (built lazily, in the
    background thread: loading a voice never delays the caller)."""

    def __init__(self, vc: dict | None = None, engines=None):
        self.vc = {**DEFAULTS, **(vc or {})}
        self._engines = engines
        self._queue: collections.deque = collections.deque()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._busy = False
        self._recent: dict = {}
        self.spoken: list = []  # (text, kind, start, end) of what was played (time.monotonic()): tests, timing

    @property
    def enabled(self) -> bool:
        return bool(self.vc.get("enabled", True)) and str(self.vc.get("engine", "auto")) != "off"

    def say(self, text: str, kind: str = "info") -> None:
        try:
            text = " ".join(str(text or "").split())
            if not text or not self.enabled:
                return
            now = time.monotonic()
            with self._cond:
                if any(t == text for _, _, t in self._queue) or now - self._recent.get(text, -1e9) < self.vc["repeat_s"]:
                    return
                self._recent[text] = now
                while len(self._queue) >= max(1, int(self.vc["max_queue"])):
                    info = [x for x in self._queue if x[1] == "info"]
                    self._queue.remove(info[0] if info else self._queue[0])
                self._queue.append((now, kind, text))
                self._cond.notify()
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._run, name="robot-pick-voice", daemon=True)
                    self._thread.start()
        except Exception as e:
            _warn_once(f"say-{type(e).__name__}", f"say() failed ({type(e).__name__}: {e}); continuing silently")

    def _run(self) -> None:
        _lower_priority()
        while True:
            try:
                with self._cond:
                    while not self._queue:
                        self._busy = False
                        self._cond.notify_all()
                        self._cond.wait()
                    t0, kind, text = self._queue.popleft()
                    self._busy = True
                if kind == "info" and time.monotonic() - t0 > self.vc["stale_s"]:
                    continue  # too late to be useful
                self._speak(text, kind)
            except Exception as e:  # never let the thread die
                _warn_once(f"run-{type(e).__name__}", f"speaker error ({type(e).__name__}: {e})")
                time.sleep(0.2)

    def _speak(self, text: str, kind: str) -> None:
        if callable(self._engines):
            try:
                self._engines = list(self._engines() or [])
            except Exception as e:
                _warn_once("engines", f"no voice engine ({type(e).__name__}: {e})")
                self._engines = []
        for eng in list(self._engines or []):
            try:
                t0 = time.monotonic()
                eng.speak(text)
                self.spoken.append((text, kind, t0, time.monotonic()))
                return
            except PlaybackError as e:
                _warn_once(f"play-{type(e).__name__}", f"playback failed ({e})")
                return
            except Exception as e:
                name = type(eng).__name__
                _warn_once(f"speak-{name}-{type(e).__name__}", f"{name} failed ({type(e).__name__}: {e}); trying the next engine")

    def drop_narration(self) -> None:
        """Forget queued "info" phrases (keep warnings and the summary)."""
        try:
            with self._cond:
                for x in [x for x in self._queue if x[1] == "info"]:
                    self._queue.remove(x)
        except Exception:
            pass

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait (at most `timeout` s) until everything queued has been spoken. True when done."""
        try:
            end = time.monotonic() + max(0.0, timeout)
            with self._cond:
                while self._queue or self._busy:
                    if self._thread is None or not self._thread.is_alive():
                        return not self._queue
                    left = end - time.monotonic()
                    if left <= 0:
                        return False
                    self._cond.wait(min(left, 0.1))
            return True
        except Exception:
            return False


# ---------------------------------------------------------------- the module-level speaker (lazy, from config.yaml)

_SPEAKER: Speaker | None = None
_LOCK = threading.Lock()


def _silenced() -> bool:
    return os.environ.get("ROBOT_PICK_VOICE", "").strip().lower() in ("0", "off", "false", "no") or \
        "PYTEST_CURRENT_TEST" in os.environ


def configure(cfg: dict | None = None, engines=None) -> Speaker:
    """(Re)build the module speaker from a full config (its `voice:` block) or a voice block. `engines` overrides
    the engine chain (tests)."""
    global _SPEAKER
    try:
        vc = dict((cfg or {}).get("voice", cfg) or {}) if isinstance(cfg, dict) else {}
        vc = {**DEFAULTS, **vc}
        if engines is None and _silenced():
            vc["enabled"] = False
        sp = Speaker(vc, engines if engines is not None else (lambda: build_engines(vc)))
    except Exception as e:
        _warn_once("configure", f"configure failed ({type(e).__name__}: {e}); silent")
        sp = Speaker({"enabled": False}, [])
    with _LOCK:
        _SPEAKER = sp
    return sp


def get() -> Speaker:
    """The module speaker, built from config.yaml on first use."""
    if _SPEAKER is None:
        cfg = None
        try:
            from robot_pick import load_config

            cfg = load_config()
        except Exception as e:
            _warn_once("config", f"config.yaml not read ({type(e).__name__}: {e}): voice defaults")
        with _LOCK:
            have = _SPEAKER is not None
        if not have:
            configure(cfg or {})
    return _SPEAKER


def say(text: str, kind: str = "info") -> None:
    """Queue a phrase; returns at once. Never raises."""
    try:
        get().say(text, kind)
    except Exception as e:
        _warn_once(f"modsay-{type(e).__name__}", f"say() failed ({type(e).__name__}: {e})")


def drain(timeout: float = 5.0) -> bool:
    try:
        return _SPEAKER.drain(timeout) if _SPEAKER is not None else True
    except Exception:
        return False


@atexit.register
def _at_exit() -> None:  # the task's summary is queued just before the process exits: let it finish (bounded)
    try:
        if isinstance(getattr(sys, "last_value", None), KeyboardInterrupt):
            return  # Ctrl+C: exit now
        if _SPEAKER is not None and _SPEAKER.enabled:
            _SPEAKER.drop_narration()  # what is still to say at exit: the warnings and the summary
            _SPEAKER.drain(float(_SPEAKER.vc.get("exit_wait_s", 6.0)))
    except Exception:
        pass


# ---------------------------------------------------------------- events -> phrases

_NUM = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
        9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
_TASK: dict = {}  # the current task: items, tries, attempts per item (for "I'll try again" and the summary)
_ONCE: set = set()  # phrases already said for this pick


def _num(n) -> str:
    n = int(round(float(n)))
    return _NUM.get(n, str(n))


def _items(xs) -> str:
    xs = [str(x) for x in xs if str(x).strip()]
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def problem(reason: str, item: str | None = None, container: str | None = None) -> str:
    """A planner/motion problem string -> plain words. Several candidates joined with ' | ' (choose_approach):
    the most common kind of problem wins."""
    item = item or "object"
    cont = container or "cup"
    r = str(reason or "").lower()
    if not r.strip():
        return "Nothing safe from here."
    if r.startswith("no ") and "located" in r:
        return f"I can't see the {item}."
    if "opening" in r and "narrow" in r:
        return f"The {cont} is too narrow."
    if r.startswith("rim ") and "high" in r:
        return f"The {cont} is too tall to reach into."
    if "did not find" in r or "not where it was" in r or "no rim" in r:
        return f"I can't find the {cont}."
    if "look pose" in r and ("could not" in r or "cannot" in r):
        return "I can't get to the look pose."
    kinds = collections.Counter()
    for part in r.split(" | "):
        if "touch the container" in part or "container rim" in part or f"touch the {cont}" in part:
            kinds["container"] += 1
        elif "would touch the" in part:
            kinds["other"] += 1
        elif any(k in part for k in ("unreachable", "outside the workspace", "work-area", "out of reach",
                                     "no checked posture", "cannot be reached", "within", "would turn")):
            kinds["reach"] += 1
        elif "above the table" in part:
            kinds["table"] += 1
        elif "cancelled" in part:
            kinds["cancelled"] += 1
        elif any(k in part for k in ("stalled", "stuck", "timeout", "timed out", "overload", "not reached", "stopped",
                                     "held", "motor_fault", "not_executed", "refused", "error")):
            kinds["stuck"] += 1
    if not kinds:
        return "Nothing safe from here."
    top = kinds.most_common(1)[0][0]
    return {"container": f"Too close to the {cont}.",
            "other": f"Something is in the way of the {item}.",
            "reach": f"The {item} is out of reach.",
            "table": "Too close to the table.",
            "stuck": "The arm got stuck.",
            "cancelled": "Stopped."}[top]


def phrase(name: str, **kw) -> tuple[str, str] | None:
    """(text, kind) for an event, or None when it says nothing. Updates the task state."""
    item = str(kw.get("item") or "object")
    cont = str(kw.get("container") or "cup")
    if name == "task_start":
        items = list(kw.get("items") or [])
        _TASK.clear()
        _TASK.update(items=items, tries=int(kw.get("tries") or 1), attempts={})
        return f"Starting: {_items(items)}.", "info"
    if name == "scanning":
        return "Scanning the table.", "info"
    if name == "picking":
        _ONCE.clear()
        n = _TASK.get("attempts", {}).get(item, 0) + 1 if _TASK else 1
        if _TASK:
            _TASK["attempts"][item] = n
        return (f"Picking the {item}." if n == 1 else f"Trying the {item} again."), "info"
    if name == "picked":
        return "Got it.", "info"
    if name == "missed":
        retry = bool(_TASK) and _TASK.get("attempts", {}).get(item, 1) < _TASK.get("tries", 1)
        first = "I dropped it." if kw.get("dropped") else "Missed it."
        return first + (" I'll try again." if retry else ""), "warn"
    if name in ("dropping", "placing"):  # once per pick (a re-aimed release plans it again)
        if name in _ONCE:
            return None
        _ONCE.add(name)
        return (f"Dropping it into the {cont}." if name == "dropping" else f"Putting it into the {cont}."), "info"
    if name == "container_off":
        cm = float(kw.get("cm") or 0)
        return (f"The {cont} is {_num(cm)} centimetres off, adjusting." if cm >= 1.5 else "Adjusting."), "info"
    if name == "no_rim":
        return f"The {cont} is not where I thought, looking for it.", "warn"
    if name == "in_container":
        if _TASK and kw.get("item"):
            _TASK.setdefault("released", set()).add(str(kw["item"]))
        return f"It's in the {cont}.", "info"
    if name == "container_moved":
        cm = float(kw.get("cm") or 0)
        return (f"The {cont} moved {_num(cm)} centimetres, adjusting." if cm >= 1.5 else f"The {cont} moved, adjusting."), "warn"
    if name == "container_lost":
        return f"I can't find the {cont}, scanning.", "warn"
    if name == "container_not_found":
        return f"I can't find the {cont}.", "warn"
    if name == "cant_reach_container":
        return f"I can't reach the {cont}. Putting it back down.", "warn"
    if name == "release_failed":
        return problem(kw.get("reason", ""), cont, cont), "warn"
    if name == "stopped":
        return problem(kw.get("reason", ""), item, kw.get("container")), "warn"
    if name == "task_stopped":
        _TASK.clear()
        return "Task stopped. " + problem(kw.get("reason", ""), kw.get("item") or cont, cont), "warn"
    if name == "task_done":  # in the cup = released into it AND not seen outside it by the final check
        items = list(kw.get("items") or _TASK.get("items") or [])
        left = kw.get("left")
        released = set(kw["released"] or ()) if "released" in kw else set(_TASK.get("released") or ())
        _TASK.clear()
        if left is None or not items:
            return "Task finished.", "done"
        left = set(left)
        done = [x for x in items if x in released and x not in left]
        out = [x for x in items if x in left]
        unsure = [x for x in items if x not in done and x not in left]
        n, k = len(items), len(done)
        if k == n:
            if n == 1:
                return f"The {items[0]} is in the {cont}.", "done"
            return (f"Both are in the {cont}." if n == 2 else f"All {_num(n)} are in the {cont}."), "done"
        text = [f"None made it into the {cont}." if k == 0 else
                f"{_num(k).capitalize()} of {_num(n)} {'is' if k == 1 else 'are'} in the {cont}."]
        if out:
            text.append(f"The {_items(out)} {'is' if len(out) == 1 else 'are'} still on the table.")
        if unsure:
            text.append(f"I'm not sure about the {_items(unsure)}.")  # never released into it, not seen outside
        return " ".join(text), "done"
    return None


def event(name: str, **kw) -> None:
    """Speak a pipeline event (see phrase()). Callable keyword values are evaluated here, so a caller's expensive
    or fragile argument cannot raise in the caller. Never raises."""
    try:
        if not get().enabled and name not in ("task_start", "picking"):  # keep the task state either way
            return
        kw = {k: (v() if callable(v) else v) for k, v in kw.items()}
        p = phrase(name, **kw)
        if p:
            say(*p)
    except Exception as e:
        _warn_once(f"event-{name}-{type(e).__name__}", f"event {name!r} failed ({type(e).__name__}: {e})")


if __name__ == "__main__":  # python -m robot_pick.app.voice "text" [--engine piper|say] [--volume 0.3]
    import argparse

    ap = argparse.ArgumentParser(description="speak a phrase with the configured voice")
    ap.add_argument("text", nargs="*", default=["Scanning the table."])
    ap.add_argument("--engine")
    ap.add_argument("--voice", help="piper voice name (models/piper/<name>.onnx)")
    ap.add_argument("--say-voice")
    ap.add_argument("--piper-dir")
    ap.add_argument("--volume", type=float)
    a = ap.parse_args()
    try:
        from robot_pick import load_config

        vc = {**DEFAULTS, **(load_config().get("voice") or {})}
    except Exception:
        vc = dict(DEFAULTS)
    for k, v in (("engine", a.engine), ("piper_voice", a.voice), ("say_voice", a.say_voice),
                 ("piper_dir", a.piper_dir), ("volume", a.volume)):
        if v is not None:
            vc[k] = v
    vc["enabled"] = True
    t = time.monotonic()
    engines = build_engines(vc)
    print(f"engines: {[getattr(e, 'key', type(e).__name__) for e in engines]} (loaded in {time.monotonic() - t:.2f} s)")
    for eng in engines[:1]:
        text = " ".join(a.text)
        t = time.monotonic()
        f = eng.file_for(text)
        t1 = time.monotonic()
        subprocess.run([eng.player, "-v", f"{eng.volume:.2f}", str(f)], check=False)
        print(f"{eng.key}: synthesized in {t1 - t:.2f} s (cached next time), played in {time.monotonic() - t1:.2f} s: {f}")
