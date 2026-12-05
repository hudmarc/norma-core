"""Grounding DINO (Hugging Face transformers): boxes for free-text phrases.

All prompts go in one caption ("red strawberry. cube. cup."), and each returned phrase is mapped back
to the prompt it came from. Weights download on first use into the Hugging Face cache (~700 MB for
grounding-dino-tiny). The image is downscaled so its long side is `max_side` px (speed on CPU).
"""
from __future__ import annotations

import cv2
import numpy as np

from robot_pick.perception.detect import Box2D, normalise_prompt


class GroundingDino:
    name = "grounding_dino"

    def __init__(self, model: str = "IDEA-Research/grounding-dino-tiny", box_threshold: float = 0.25,
                 text_threshold: float = 0.2, max_side: int = 800, device: str = "cpu"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model).to(device).eval()
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.max_side, self.device = max_side, device

    def detect(self, img_bgr: np.ndarray, prompts: list[str]) -> list[Box2D]:
        classes = list(dict.fromkeys(normalise_prompt(p) for p in prompts if p.strip()))
        if not classes:
            return []
        h, w = img_bgr.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        caption = ". ".join(classes) + "."
        inputs = self.processor(images=rgb, text=caption, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=self.box_threshold, text_threshold=self.text_threshold,
            target_sizes=[(h, w)])[0]
        out = []
        for box, score, phrase in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), res["labels"]):
            label = _best_class(phrase, classes)
            if label is not None:
                out.append(Box2D(label, float(score), tuple(float(v) for v in box), phrase=phrase))
        return out


def _best_class(phrase: str, classes: list[str]) -> str | None:
    """The prompt a returned phrase belongs to: exact, then the one sharing the most words."""
    p = normalise_prompt(phrase)
    if p in classes:
        return p
    words = set(p.split())
    best = max(classes, key=lambda c: (len(words & set(c.split())), -abs(len(c) - len(p))))
    return best if words & set(best.split()) else None
