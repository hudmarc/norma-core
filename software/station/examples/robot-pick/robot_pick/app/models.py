"""What the robot tools load before the first look, how far along that is, and which models it is.

Loading (Scene in app/scene.py) goes through these stages, in this order. The slow ones are the
models: the stereo depth network (ONNX) and the detector (Grounding DINO ~700 MB from Hugging Face on
first use, YOLO-World ~25 MB plus its CLIP text encoder). Progress counts finished stages weighted by
how long each took the last time (data/model_load_times.json), so a second start gives a realistic
bar. The first start, or another backend, uses the rough defaults below. A running stage counts in
proportion to its elapsed time against that expectation, capped at 95 %, so the bar keeps moving but
never claims to be done early.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from robot_pick import ROOT

TIMES_FILE = ROOT / "data" / "model_load_times.json"

# name, label, rough seconds when nothing was measured yet (detector: per backend)
STAGES = [
    ("arm", "arm API connection (camera pose)", 0.2),
    ("hand_eye", "hand-eye calibration", 0.1),
    ("depth", "stereo depth model", 2.0),
    ("detector", "object detector", {"grounding_dino": 20.0, "yolo_world": 10.0, "colour": 0.1}),
    ("cameras", "stereo cameras", 3.0),
    ("memory", "object memory", 0.1),
    ("self_mask", "self mask", 0.1),
]


def _load_times() -> dict:
    try:
        return json.loads(TIMES_FILE.read_text())
    except (OSError, ValueError):
        return {}


class LoadProgress:
    """Thread-safe progress of one load at a time. scene.Scene calls stage(name) as it starts each stage."""

    def __init__(self):
        self._m = threading.Lock()
        self.state = "idle"  # idle | loading | ready | error
        self.backend: str | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.error: str | None = None
        self.notes: dict[str, str] = {}
        self._stages: list[dict] = []

    def start(self, backend: str) -> None:
        past = _load_times().get(backend, {})
        with self._m:
            self.state, self.backend, self.error = "loading", backend, None
            self.started_at, self.finished_at = time.time(), None
            self.notes = {}
            self._stages = []
            for name, label, rough in STAGES:
                rough = rough.get(backend, 5.0) if isinstance(rough, dict) else rough
                measured = past.get(name)
                self._stages.append({"name": name, "label": label, "state": "pending", "seconds": None,
                                     "expected_s": round(float(measured if measured is not None else rough), 1),
                                     "measured": measured is not None, "_t0": None})

    def stage(self, name: str, note: str | None = None) -> None:
        """Start stage `name` (the running one, if any, is done)."""
        now = time.time()
        with self._m:
            for s in self._stages:
                if s["state"] == "running":
                    s["state"], s["seconds"] = "done", round(now - s["_t0"], 2)
                if s["name"] == name:
                    s["state"], s["_t0"] = "running", now
            if note:
                self.notes[name] = note

    def finish(self) -> None:
        now = time.time()
        with self._m:
            for s in self._stages:
                if s["state"] == "running":
                    s["state"], s["seconds"] = "done", round(now - s["_t0"], 2)
                elif s["state"] == "pending":
                    s["state"], s["seconds"] = "done", 0.0
            self.state, self.finished_at = "ready", now
            times = {s["name"]: s["seconds"] for s in self._stages}
        try:  # remember how long each stage took, per backend, for the next start's bar
            all_times = _load_times()
            all_times[self.backend or "?"] = times
            TIMES_FILE.parent.mkdir(parents=True, exist_ok=True)
            TIMES_FILE.write_text(json.dumps(all_times, indent=1))
        except OSError:
            pass

    def fail(self, err: BaseException) -> None:
        now = time.time()
        with self._m:
            for s in self._stages:
                if s["state"] == "running":
                    s["state"], s["seconds"] = "failed", round(now - s["_t0"], 2)
            self.state, self.finished_at, self.error = "error", now, f"{type(err).__name__}: {err}"

    def snapshot(self) -> dict:
        now = time.time()
        with self._m:
            stages = [{k: v for k, v in s.items() if k != "_t0"} for s in self._stages]
            running = next((s for s in self._stages if s["state"] == "running"), None)
            total = sum(s["expected_s"] for s in self._stages) or 1.0
            done = sum(s["expected_s"] for s in self._stages if s["state"] == "done")
            if running is not None:
                frac = min(0.95, (now - running["_t0"]) / max(running["expected_s"], 0.1))
                done += frac * running["expected_s"]
                stages[self._stages.index(running)]["elapsed_s"] = round(now - running["_t0"], 1)
            progress = 1.0 if self.state == "ready" else (0.0 if self.state == "idle" else min(done / total, 0.99))
            end = self.finished_at or now
            return {
                "state": self.state, "progress": round(progress, 3), "percent": round(progress * 100),
                "backend": self.backend,
                "stage": running["name"] if running else None,
                "stage_label": running["label"] if running else None,
                "elapsed_s": None if self.started_at is None else round(end - self.started_at, 1),
                "remaining_s": (None if self.state != "loading" else
                                round(max(0.0, sum(s["expected_s"] for s in self._stages if s["state"] != "done")
                                          - (now - running["_t0"] if running else 0.0)), 1)),
                "estimate_from": ("last load" if self._stages and all(s["measured"] for s in self._stages)
                                  else "defaults" if self._stages else None),
                "stages": stages, "notes": dict(self.notes), "error": self.error,
            }


def detector_cached(cfg: dict, backend: str) -> bool | None:
    """Are the detector's weights already on disk (no download needed)? None when it has none."""
    sub = cfg["detect"].get(backend, {}) or {}
    if backend == "yolo_world":
        return (ROOT / "models" / "yolo_world" / sub.get("weights", "yolov8s-worldv2.pt")).is_file()
    if backend == "grounding_dino":
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
        except ImportError:
            return None
        repo = sub.get("model", "IDEA-Research/grounding-dino-tiny")
        snap = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots"
        return snap.is_dir() and any(f.suffix in (".safetensors", ".bin") for f in snap.rglob("*"))
    return None


def describe_models(cfg: dict, backend: str | None, scene=None, agent=None) -> dict:
    """Which models: configured, and loaded (scene not None) with what they actually run on."""
    backend = backend or cfg["detect"]["backend"]
    sub = cfg["detect"].get(backend, {}) or {}
    det = getattr(scene, "detector", None)
    detector = {"backend": backend, "loaded": det is not None,
                "model": {"grounding_dino": sub.get("model", "IDEA-Research/grounding-dino-tiny"),
                          "yolo_world": sub.get("weights", "yolov8s-worldv2.pt")}.get(backend),
                "device": getattr(det, "device", None) if det is not None else None,
                "weights_on_disk": detector_cached(cfg, backend)}
    d = cfg["depth"]
    dm = getattr(getattr(scene, "depth", None), "model", None)
    depth = {"model": d.get("model", "crestereo"), "size": d.get("size", "240x320"), "loaded": dm is not None,
             "file": str(getattr(dm, "path", "")) or None if dm is not None else None,
             "providers": dm.session.get_providers() if dm is not None and hasattr(dm, "session") else None}
    if d.get("model") == "hitnet":
        depth["variant"] = d.get("variant", "middlebury_d400")
    from robot_pick.agent.agent import DEFAULT_MODEL
    import os

    claude = {"model": getattr(agent, "model", None) or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL),
              "started": agent is not None,
              "note": "Claude runs on Anthropic's API; it starts with the first chat message"}
    return {"detector": detector, "depth": depth, "agent": claude}
