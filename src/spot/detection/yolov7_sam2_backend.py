"""YOLOv7 (boxes) + SAM2 (masks) backend (moved from scripts/yolov7_sam2_node.py)."""

import contextlib
import gc
import os
from typing import List, Optional

import cv2
import numpy as np

from spot.detection.detection_base import (Detection, DetectorBackend, MODELS_DIR, check_weights_file,
                                           inference_size)

SAM2_DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


def _sam2_default_checkpoint() -> str:
    import sam2
    root = os.path.dirname(os.path.dirname(sam2.__file__))
    return f"{root}/checkpoints/sam2.1_hiera_tiny.pt"


def _import_yolov7():
    # pip package "yolov7detect" (module "yolov7"). The repo root contains a
    # yolov7.py that shadows it when the root is on sys.path.
    import yolov7
    if not hasattr(yolov7, "load"):
        raise ImportError(f"'import yolov7' resolved to {yolov7.__file__} instead of the pip "
                          "yolov7detect package - remove the shadowing file from sys.path")
    return yolov7


class YOLOv7SAM2Backend(DetectorBackend):
    name = "yolov7-sam2"
    default_weights = f"{MODELS_DIR}/best.7.10.pt"  # was hard-coded in yolov7_sam2_node.py

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.sam2_predictor = None
        self.sam2_bf16 = False

    def load(self, weights: Optional[str] = None, device: Optional[str] = None,
             allow_download: bool = False, sam2_checkpoint: Optional[str] = None,
             sam2_config: Optional[str] = None, sam2_bf16: bool = False, **opts) -> None:
        import torch
        yolov7 = _import_yolov7()
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        path = self._resolve_weights(weights)
        # yolov7.load() silently tries to download unknown names from GitHub.
        check_weights_file(path, allow_download)
        ckpt = sam2_checkpoint or _sam2_default_checkpoint()
        check_weights_file(ckpt, False)
        dev = self._resolve_device(device)

        model = yolov7.load(path)
        if dev.startswith("cuda"):
            model = model.to(dev)
            # global flags, same as the old _setup_cuda_optimizations()
            if torch.cuda.get_device_properties(torch.device(dev)).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        predictor = SAM2ImagePredictor(build_sam2(sam2_config or SAM2_DEFAULT_CONFIG, ckpt, device=dev))

        names = model.names
        self.class_names = ({int(k): str(v) for k, v in names.items()} if isinstance(names, dict)
                            else {i: str(n) for i, n in enumerate(names)})
        self.model, self.sam2_predictor = model, predictor
        # The old node called torch.autocast(...).__enter__() in __init__, but
        # autocast is per-thread, so the rospy callback thread actually ran SAM2
        # in fp32. Default False keeps that behaviour; True enables bf16 SAM2.
        self.sam2_bf16 = bool(sam2_bf16) and dev.startswith("cuda")
        self.weights, self.device, self.loaded = path, dev, True

    def infer(self, bgr: np.ndarray, conf_threshold: float = 0.25) -> List[Detection]:
        import torch

        self.model.conf = float(conf_threshold)  # autoShape NMS threshold (default 0.25)
        # BGR array passed as-is, exactly like the old node (keeps its accuracy).
        # size: 640 for one view, N*640 for N views side by side (/camera_insta: 1280)
        p = self.model(bgr, size=inference_size(bgr.shape)).pred[0]
        if len(p) == 0:
            return []
        p = p.detach().cpu()
        boxes = p[:, :4].numpy()
        conf = p[:, 4].numpy()
        cats = p[:, 5].numpy().astype(int)

        amp = (torch.autocast("cuda", dtype=torch.bfloat16) if self.sam2_bf16
               else contextlib.nullcontext())
        with torch.no_grad(), amp:
            self.sam2_predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            masks, _, _ = self.sam2_predictor.predict(
                point_coords=None, point_labels=None,
                box=boxes.astype(np.int32),  # old code passed box.int()
                multimask_output=False)
        masks = np.asarray(masks)
        if masks.ndim == 4:  # (N, 1, H, W) for several boxes, (1, H, W) for one
            masks = masks[:, 0]
        masks = masks > 0.5

        return [Detection(class_id=int(cats[i]), score=float(conf[i]),
                          bbox_xyxy=tuple(float(v) for v in boxes[i]),
                          class_name=self.class_names.get(int(cats[i]), ""),
                          mask=masks[i] if i < len(masks) else None)
                for i in range(len(cats))]

    def unload(self) -> None:
        self.model = None
        self.sam2_predictor = None
        self.loaded = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
