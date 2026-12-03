"""YOLOv8-seg backend (moved from spot_base.yolo_seg)."""

import gc
from typing import List, Optional

import numpy as np

from spot.detection.detection_base import (Detection, DetectorBackend, MODELS_DIR, check_weights_file,
                                           inference_size)


class YOLOv8Backend(DetectorBackend):
    name = "yolov8"
    default_weights = f"{MODELS_DIR}/yolov8m-seg.pt"  # was hard-coded in spot_base.py

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.imgsz = 640  # inference size for one view, see inference_size()

    def load(self, weights: Optional[str] = None, device: Optional[str] = None,
             allow_download: bool = False, **opts) -> None:
        from ultralytics import YOLO

        path = self._resolve_weights(weights)
        # *.yaml builds an untrained model from the ultralytics config (tests).
        if not path.endswith((".yaml", ".yml")):
            check_weights_file(path, allow_download)
        dev = self._resolve_device(device)
        model = YOLO(path)
        model.to(dev)
        self.model = model
        # the size the weights were trained with (ultralytics' default, e.g. 1280
        # for techspark_seg_v2), else 640
        trained = getattr(model, "overrides", {}).get("imgsz")
        self.imgsz = trained if isinstance(trained, int) else 640
        self.class_names = {int(k): str(v) for k, v in model.names.items()}
        self.weights, self.device, self.loaded = path, dev, True

    def infer(self, bgr: np.ndarray, conf_threshold: float = 0.25) -> List[Detection]:
        # retina_masks=True returns masks already in original image size. The
        # old code resized the letterboxed (padded) mask straight to the image
        # size, which shifted masks vertically for 16:9 images.
        r = self.model.predict(source=bgr, conf=conf_threshold, retina_masks=True,
                               imgsz=inference_size(bgr.shape, self.imgsz),
                               save=False, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
        h, w = bgr.shape[:2]
        out = []
        for j in range(len(cls)):
            m = None
            if masks is not None:
                m = masks[j]
                if m.shape != (h, w):  # safety net; should not happen with retina_masks
                    import cv2
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            out.append(Detection(class_id=int(cls[j]), score=float(conf[j]),
                                 bbox_xyxy=tuple(float(v) for v in xyxy[j]),
                                 class_name=self.class_names.get(int(cls[j]), ""), mask=m))
        return out

    def unload(self) -> None:
        self.model = None
        self.loaded = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
