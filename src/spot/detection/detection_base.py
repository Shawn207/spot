"""Backend-agnostic detector interface.

No rclpy in this file, so backends can be tested with plain python3 (in a
shell that sourced the workspace).
"""

import abc
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from ament_index_python.packages import get_package_share_directory

# <install>/share/spot: config/ and models/ (links to the sources with --symlink-install)
SHARE_DIR = get_package_share_directory("spot")
# Where default weights live; override with the SPOT_MODELS_DIR env variable.
MODELS_DIR = os.environ.get("SPOT_MODELS_DIR") or os.path.join(SHARE_DIR, "models")


def check_weights_file(path: str, allow_download: bool = False) -> None:
    """Fail fast (no network access) when a weights file is missing.

    Both ultralytics and yolov7detect try to download missing weights from
    GitHub, which hangs or silently fetches the wrong model on a typo. Only
    allow that when explicitly requested.
    """
    if not path:
        raise FileNotFoundError("no weights path given and backend has no default")
    if not os.path.isfile(path) and not allow_download:
        raise FileNotFoundError(f"weights file not found: {path} "
                                "(set -p allow_weight_download:=true to let the library download it)")


def inference_size(shape, base: int = 640) -> int:
    """Network input size (long side) for an image of `shape` (H, W, ...).

    `base` is the size for ONE view. An image made of N square-ish views side
    by side (W ~ N*H, e.g. /camera_insta = front|back fisheye, N=2) is run at
    N*base, so every view keeps the resolution it would have on its own.
    Without this a 2880x1440 stitched image is squeezed to 640x320 and most
    objects are lost. 16:9 images (N = 1) are unaffected.
    """
    h, w = int(shape[0]), int(shape[1])
    n = max(1, max(h, w) // max(1, min(h, w)))
    return int(base) * n


@dataclass
class Detection:
    """One detected object, in ORIGINAL image pixel coordinates."""

    class_id: int
    score: float
    bbox_xyxy: Tuple[float, float, float, float]  # x1, y1, x2, y2
    class_name: str = ""
    # HxW bool array with the same size as the input image, or None when the
    # backend produces no segmentation.
    mask: Optional[np.ndarray] = None

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def size(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return abs(x2 - x1), abs(y2 - y1)


class DetectorBackend(abc.ABC):
    """A detection model that can be loaded, run and released at runtime.

    Lifecycle: backend = Cls(); backend.load(...); backend.infer(...) * N;
    backend.unload(). A backend instance is loaded at most once; to switch
    weights, create a new instance (this is what allows loading the new model
    in the background while the old one keeps serving).

    Thread safety: infer() is NOT required to be thread-safe; the caller
    (DetectorManager) serializes calls.
    """

    # Backend name (key in detection_manager.BACKENDS); used as the header.frame_id prefix.
    name: str = ""
    # Weights used when load() is called with weights=None or "".
    default_weights: str = ""

    def __init__(self) -> None:
        self.loaded: bool = False
        self.weights: Optional[str] = None
        self.device: Optional[str] = None
        self.class_names: Dict[int, str] = {}

    @abc.abstractmethod
    def load(self, weights: Optional[str] = None, device: Optional[str] = None, **opts) -> None:
        """Load the model. Must raise on failure and leave self.loaded False."""

    @abc.abstractmethod
    def infer(self, bgr: np.ndarray, conf_threshold: float = 0.25) -> List[Detection]:
        """Run detection on one HxWx3 uint8 BGR image."""

    @abc.abstractmethod
    def unload(self) -> None:
        """Release the model and its GPU memory. Safe to call twice."""

    # helpers for subclasses ------------------------------------------------

    def _resolve_weights(self, weights: Optional[str]) -> str:
        return weights if weights else self.default_weights

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        if device:
            return device
        import torch  # lazy: keep `import spot.detection` cheap
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def __repr__(self) -> str:
        state = "loaded" if self.loaded else "unloaded"
        return f"<{type(self).__name__} name={self.name!r} weights={self.weights!r} {state}>"
