"""Debug pictures of one observation: the depth map in colour, and the stereo pair overlaid.

depth_colour: near = red/yellow, far = blue (turbo), no depth = black, with a scale bar in cm. The range
is the 2nd-98th percentile of the valid depth, so a few wild pixels do not wash it out.

anaglyph: the rectified left image in the blue channel, the rectified right image in the red. Rectified
rows line up, so each point appears twice on the same row, shifted by its disparity: far things (the
table) overlap more, near things show wider blue/red fringes. Vertical fringes mean the rectification
(stereo calibration) is off.
"""
from __future__ import annotations

import cv2
import numpy as np


def depth_colour(depth_m: np.ndarray, *, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """(H, W) depth in metres (NaN/<=0 = none) -> BGR image with a scale bar along the bottom."""
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if valid.any():
        p_lo, p_hi = np.percentile(depth_m[valid], [2, 98])
        lo = p_lo if lo is None else lo
        hi = p_hi if hi is None else hi
    else:
        lo, hi = 0.0, 1.0
    hi = max(hi, lo + 1e-3)
    t = np.clip((np.nan_to_num(depth_m, nan=hi) - lo) / (hi - lo), 0, 1)
    img = cv2.applyColorMap(((1 - t) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)  # near = high = red
    img[~valid] = 0
    h, w = img.shape[:2]
    bar_h = max(24, h // 20)
    ramp = np.tile(np.linspace(255, 0, w, dtype=np.float32), (bar_h, 1)).astype(np.uint8)
    bar = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)
    scale = h / 1080
    for x, text in ((10, f"{lo * 100:.0f} cm (near)"), (w - int(260 * scale) - 10, f"{hi * 100:.0f} cm (far)")):
        cv2.putText(bar, text, (x, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale + 0.2, (0, 0, 0),
                    max(1, int(2 * scale)))
    frac = 100.0 * valid.mean()
    cv2.putText(img, f"depth valid {frac:.0f}%", (10, int(40 * scale) + 10), cv2.FONT_HERSHEY_SIMPLEX,
                1.2 * scale, (255, 255, 255), max(1, int(3 * scale)))
    return np.vstack([img, bar])


def anaglyph(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """Left in blue, right in red (BGR order: channel 0 = blue, 2 = red), green empty."""
    gl = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    return np.dstack([gl, np.zeros_like(gl), gr])
