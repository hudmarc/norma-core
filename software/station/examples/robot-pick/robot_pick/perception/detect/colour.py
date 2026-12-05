"""HSV colour blobs: no model. A prompt's colour words choose the colours ("red strawberry" -> red);
a prompt without one matches every colour blob. Ranges from voice-pick's table_vision.py, plus a few."""
from __future__ import annotations

import cv2
import numpy as np

from robot_pick.perception.detect import Box2D, split_query

# OpenCV HSV: hue 0-179. Saturation/brightness minimums keep the grey table, white paper and shadows out.
COLOURS = {
    "red": [((0, 120, 70), (8, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "orange": [((9, 120, 90), (19, 255, 255))],
    "yellow": [((20, 100, 100), (35, 255, 255))],
    "green": [((40, 90, 50), (85, 255, 255))],
    "blue": [((95, 120, 50), (130, 255, 255))],
    "purple": [((131, 80, 50), (160, 255, 255))],
}


def colour_mask(img_bgr: np.ndarray, colour: str) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[colour]:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return m


class ColourBlobs:
    name = "colour"

    def __init__(self, min_area_px: int = 1500):
        self.min_area = min_area_px

    def detect(self, img_bgr: np.ndarray, prompts: list[str]) -> list[Box2D]:
        out = []
        for prompt in prompts:
            colours, noun = split_query(prompt)
            for colour in (colours & COLOURS.keys()) or COLOURS.keys():
                m = cv2.morphologyEx(colour_mask(img_bgr, colour), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                n, _, stats, _ = cv2.connectedComponentsWithStats(m)
                for i in range(1, n):
                    x, y, w, h, area = stats[i]
                    if area < self.min_area:
                        continue
                    score = float(area) / (w * h)  # fill ratio: blobs score higher than streaks
                    label = " ".join(p for p in (colour, noun) if p) if (colours or noun) else colour
                    out.append(Box2D(label, score, (float(x), float(y), float(x + w), float(y + h)), phrase=colour))
        return out
