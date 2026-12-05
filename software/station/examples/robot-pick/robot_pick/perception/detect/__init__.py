"""Zero-shot 2D detection from text prompts, behind one interface. config.yaml `detect.backend` picks:

  yolo_world      YOLO-World v2 (ultralytics) with its CLIP text encoder: ~0.3-1 s per frame on CPU
  grounding_dino  Grounding DINO (Hugging Face transformers): better at phrases, several s per frame
  colour          HSV colour blobs, no model: for tests and as a fallback ("red" finds red things)

Every backend returns Box2D in the pixel frame of the image it was given (the rectified left image).
Segmentation is not done here: perception/objects.py separates the object from the table inside the
box with stereo depth and the known table plane, so no SAM is needed.

Adding a backend: a module in this package with a class that has
    name: str
    def detect(self, img_bgr, prompts: list[str]) -> list[Box2D]
and a line in make_detector().
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

COLOUR_WORDS = {"red", "green", "blue", "yellow", "orange", "purple", "pink", "white", "black", "grey", "gray", "brown"}


@dataclass
class Box2D:
    label: str  # the prompt it answers (normalised, e.g. "strawberry")
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in px
    phrase: str = ""  # what the model actually matched, when it differs from the prompt
    extra: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


def normalise_prompt(p: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", p.lower())).strip()


MEASURED_COLOURS = {"red", "orange", "yellow", "green", "blue", "purple"}  # perception/detect/colour.py measures these


def canonical_label(label: str) -> str:
    """'red ball' -> 'ball': colours we measure from the pixels are not part of an object's name (the
    detector's colour word is unreliable, and 'ball' / 'red ball' must be one object in memory). Colours we
    cannot measure (white, black, ...) stay: 'white tube'."""
    words = normalise_prompt(label).split()
    kept = [w for w in words if w not in MEASURED_COLOURS]
    return " ".join(kept) or " ".join(words)


def split_query(query: str) -> tuple[set[str], str]:
    """'Grab the red strawberry' -> ({'red'}, 'strawberry'): colour words and the object noun phrase."""
    filler = {"grab", "pick", "get", "take", "the", "a", "an", "up", "please", "me", "one", "that", "this", "object", "thing"}
    words = normalise_prompt(query).split()
    colours = {w for w in words if w in COLOUR_WORDS}
    noun = " ".join(w for w in words if w not in COLOUR_WORDS and w not in filler)
    return colours, noun


def nms(boxes: list[Box2D], iou: float = 0.6) -> list[Box2D]:
    """Across labels: keep the best-scoring box where two overlap more than `iou`."""
    out: list[Box2D] = []
    for b in sorted(boxes, key=lambda b: -b.score):
        if all(_iou(b.box, k.box) < iou for k in out):
            out.append(b)
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def make_detector(cfg: dict):
    """The backend named in cfg['detect']['backend'], configured from its own sub-section."""
    d = cfg["detect"]
    name = d["backend"]
    sub = d.get(name, {}) or {}
    if name == "yolo_world":
        from robot_pick.perception.detect.yolo_world import YoloWorld
        return YoloWorld(**sub)
    if name == "grounding_dino":
        from robot_pick.perception.detect.grounding_dino import GroundingDino
        return GroundingDino(**sub)
    if name == "colour":
        from robot_pick.perception.detect.colour import ColourBlobs
        return ColourBlobs(**sub)
    raise ValueError(f"detect.backend {name!r}: use yolo_world | grounding_dino | colour")


def crop_box(img: np.ndarray, box, pad: float = 0.0) -> np.ndarray:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0 = int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h))
    x1, y1 = int(min(img.shape[1], x1 + pad * w)), int(min(img.shape[0], y1 + pad * h))
    return img[y0:y1, x0:x1]
