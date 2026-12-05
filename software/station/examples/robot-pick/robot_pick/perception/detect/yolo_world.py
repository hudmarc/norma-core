"""YOLO-World v2 (ultralytics): open-vocabulary boxes from text prompts.

The class list is the prompt list: set_classes() runs the CLIP text encoder once per new list (cached;
the first call in a process also loads CLIP, ~9 s here). Weights download on first use into
models/yolo_world/ (~25 MB for the s model).

colour_prompts: YOLO-World scores a bare noun low and a coloured one high. On the gripper camera's view
a red ball scored 0.04 as "ball" but 0.43 as "red ball". So each prompt without a colour word is also
asked as "<colour> <prompt>" for the colours perception can measure, and a hit on one of those is
reported under the plain prompt ("ball"). The model's colour word is not trusted: it called the same
ball "red" in one camera and "orange" in the other. The object's colour is measured from its pixels.
"""
from __future__ import annotations

import os

import numpy as np

from robot_pick import ROOT
from robot_pick.perception.detect import COLOUR_WORDS, Box2D, normalise_prompt

EXPAND_COLOURS = ("red", "orange", "yellow", "green", "blue", "purple")  # the ones perception/detect/colour.py measures


class YoloWorld:
    name = "yolo_world"

    def __init__(self, weights: str = "yolov8s-worldv2.pt", imgsz: int = 640, conf: float = 0.05,
                 device: str = "cpu", colour_prompts: bool = True):
        os.environ.setdefault("YOLO_OFFLINE", "1")  # no update checks / telemetry
        from ultralytics import YOLOWorld

        path = ROOT / "models" / "yolo_world" / weights
        path.parent.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        try:  # ultralytics downloads a bare name into the working directory
            os.chdir(path.parent)
            self.model = YOLOWorld(weights)
        finally:
            os.chdir(cwd)
        self.imgsz, self.conf, self.device, self.colour_prompts = imgsz, conf, device, colour_prompts
        self._classes: tuple[str, ...] = ()

    def classes_for(self, prompts: list[str]) -> dict[str, str]:
        """{class asked of the model: prompt it reports as}, explicit prompts first."""
        src = {}
        for p in prompts:
            if p.strip():
                n = normalise_prompt(p)
                src.setdefault(n, n)
        if self.colour_prompts:
            for p in list(src):
                if not COLOUR_WORDS & set(p.split()):
                    for c in EXPAND_COLOURS:
                        src.setdefault(f"{c} {p}", p)
        return src

    def detect(self, img_bgr: np.ndarray, prompts: list[str]) -> list[Box2D]:
        src = self.classes_for(prompts)
        classes = tuple(src)
        if not classes:
            return []
        if classes != self._classes:
            self.model.set_classes(list(classes))
            self._classes = classes
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for xyxy, score, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            cls = classes[int(c)]
            out.append(Box2D(src[cls], float(score), tuple(float(v) for v in xyxy), phrase=cls))
        return out
