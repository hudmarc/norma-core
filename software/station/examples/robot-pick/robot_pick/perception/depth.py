"""Stereo depth with pretrained CREStereo (Li et al., CVPR 2022), zero-shot, via ONNX Runtime.

Weights: PINTO model zoo 284_CREStereo (Apache-2.0), "combined" ONNX exports with 5 refinement
iterations, fixed input sizes. Download (~355 MB archive, keep only *combined*):
    mkdir -p models/crestereo && cd models/crestereo
    curl -fL https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/284_CREStereo/non_tensorrt/resources_iter5.tar.gz \
      | tar -xz --include='*combined*'

Input: a RECTIFIED pair (rows aligned, see perception/stereo_calib.py), BGR uint8 as OpenCV gives it.
Output: disparity in pixels of the input image (left view), and depth = fx * baseline / disparity.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from robot_pick import ROOT

MODEL_DIR = ROOT / "models" / "crestereo"
SIZES = ["240x320", "320x480", "360x640", "380x480", "480x640", "720x1280"]  # model input HxW


class CREStereo:
    def __init__(self, size: str = "360x640", providers: list[str] | None = None, model_dir: Path = MODEL_DIR,
                 iters: int = 5):
        path = model_dir / f"crestereo_combined_iter{iters}_{size}.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: see the download note at the top of {__file__}")
        self.h, self.w = map(int, size.split("x"))
        self.path = path
        self.session = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        self.last_ms = 0.0

    @staticmethod
    def _prep(img_bgr: np.ndarray, w: int, h: int) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32))  # 0..255, no normalisation

    def disparity(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        """Disparity (px, >= 0) at the INPUT image's resolution, for the left view."""
        H, W = left_bgr.shape[:2]
        feeds = {
            "init_left": self._prep(left_bgr, self.w // 2, self.h // 2),
            "init_right": self._prep(right_bgr, self.w // 2, self.h // 2),
            "next_left": self._prep(left_bgr, self.w, self.h),
            "next_right": self._prep(right_bgr, self.w, self.h),
        }
        t = time.perf_counter()
        flow = self.session.run(None, feeds)[0][0, 0]  # horizontal flow at model resolution
        self.last_ms = (time.perf_counter() - t) * 1000
        disp = np.abs(flow) * (W / self.w)  # model px -> input px
        return cv2.resize(disp, (W, H), interpolation=cv2.INTER_LINEAR)


def depth_from_disparity(disp: np.ndarray, fx: float, baseline_m: float, min_disp: float = 0.5,
                         edge_px: int = 8) -> np.ndarray:
    """Metric depth (m) along the camera's optical axis. NaN where the disparity is too small to trust,
    and where the match would lie outside the right image (u - disp < edge_px): that left strip of the
    left image is not seen by the right camera, and up close it is wide (~500 px at 10 cm), so a
    network's disparity there is invented."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = fx * baseline_m / disp
    u = np.arange(disp.shape[1])[None, :]
    z[(disp < min_disp) | (u - disp < edge_px)] = np.nan
    return z


class HitNet:
    """Pretrained HITNet (Tankovich et al., CVPR 2021), PINTO model zoo 142_HITNET ONNX export.

    Variants: middlebury_d400 (colour, disparities up to 400 px: suits close range) and
    flyingthings_finalpass_xl. Files: models/hitnet/<variant>/saved_model_<HxW>/model_float32_opt.onnx
    """

    def __init__(self, size: str = "240x320", variant: str = "middlebury_d400", providers: list[str] | None = None,
                 model_dir: Path = ROOT / "models" / "hitnet"):
        path = model_dir / variant / f"saved_model_{size}" / "model_float32_opt.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: see the HitNet note in {__file__}")
        self.h, self.w = map(int, size.split("x"))
        self.path = path
        self.session = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.last_ms = 0.0

    def _prep(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0

    def disparity(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        H, W = left_bgr.shape[:2]
        x = np.concatenate([self._prep(left_bgr), self._prep(right_bgr)], axis=0)[None]
        t = time.perf_counter()
        disp = self.session.run(None, {self.input: np.ascontiguousarray(x)})[0][0, :, :, 0]
        self.last_ms = (time.perf_counter() - t) * 1000
        disp = np.abs(disp) * (W / self.w)
        return cv2.resize(disp, (W, H), interpolation=cv2.INTER_LINEAR)


def make_model(depth_cfg: dict):
    """From config.yaml's depth section: model crestereo | crestereo2 | hitnet."""
    kind, size = depth_cfg.get("model", "crestereo"), depth_cfg.get("size", "240x320")
    if kind == "hitnet":
        return HitNet(size, depth_cfg.get("variant", "middlebury_d400"))
    if kind == "crestereo2":
        return CREStereo(size, model_dir=ROOT / "models" / "crestereo_iter2", iters=2)
    return CREStereo(size)
