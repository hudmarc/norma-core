"""YOLO-World v2 (ultralytics): open-vocabulary boxes from text prompts.

The class list is the prompt list: set_classes() runs the CLIP text encoder once per new list (cached).
Weights download on first use into models/yolo_world/ (~25 MB for the s model).
"""
from __future__ import annotations

import os

import numpy as np

from robot_pick import ROOT
from robot_pick.perception.detect import Box2D, normalise_prompt


class YoloWorld:
    name = "yolo_world"

    def __init__(self, weights: str = "yolov8s-worldv2.pt", imgsz: int = 640, conf: float = 0.05,
                 device: str = "cpu"):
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
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self._classes: tuple[str, ...] = ()

    def detect(self, img_bgr: np.ndarray, prompts: list[str]) -> list[Box2D]:
        classes = tuple(dict.fromkeys(normalise_prompt(p) for p in prompts if p.strip()))
        if not classes:
            return []
        if classes != self._classes:
            self.model.set_classes(list(classes))
            self._classes = classes
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for xyxy, score, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            out.append(Box2D(classes[int(c)], float(score), tuple(float(v) for v in xyxy)))
        return out
