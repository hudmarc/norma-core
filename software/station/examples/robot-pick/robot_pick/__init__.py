"""Language-driven zero-shot pick with the NormaCore ElRobot. See PLAN.md and docs/STATUS.md."""
import os
from pathlib import Path

# OpenCV's OpenCL path on this Mac only produces cache errors; must be set before cv2 is imported.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
