"""The two gripper cameras (eye-in-hand, looking down past the jaws) as one stereo source."""
from __future__ import annotations

import time

import cv2
import numpy as np


class StereoCamera:
    """Opens both webcams; read() grabs both back to back (~15 ms apart at 30 Hz), then decodes.

    They are not hardware-synced: only observe with the arm standing still.
    """

    def __init__(self, left_index: int, right_index: int, width: int = 1920, height: int = 1080):
        self.caps = []
        for i in (left_index, right_index):
            cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not cap.isOpened():
                raise RuntimeError(f"camera {i} didn't open (index, permission, or in use)")
            self.caps.append(cap)
        for _ in range(10):  # auto exposure settles
            self.read()

    def read(self) -> tuple[np.ndarray, np.ndarray, float]:
        t = time.time()
        for c in self.caps:
            c.grab()
        frames = [c.retrieve()[1] for c in self.caps]
        if any(f is None for f in frames):
            raise RuntimeError("camera returned no frame")
        return frames[0], frames[1], t

    def close(self) -> None:
        for c in self.caps:
            c.release()

    @classmethod
    def from_config(cls, cfg: dict) -> "StereoCamera":
        c = cfg["cameras"]
        return cls(c["left"]["index"], c["right"]["index"], c["width"], c["height"])
