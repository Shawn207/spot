#!/usr/bin/env python3
"""Step 0: record what the ORIGINAL detector code outputs on test images.

Reproduces the inference calls of the unmodified code paths:
  yolov8      : spot_base.py yolo_seg (YOLO(...).predict, masks resized to original size)
  yolov7-sam2 : yolov7_sam2_node.py (yolov7.load + SAM2, autocast entered in the
                constructor thread, inference run in ANOTHER thread like the rospy
                subscriber callback)

The JSON written here is what steps 2/3 compare the new backends against.

  source /root/spot_ws/devel/setup.bash
  python3 /root/spot_ws/src/spot/test/record_baseline.py --model yolov8
  python3 /root/spot_ws/src/spot/test/record_baseline.py --model yolov7-sam2
"""

import argparse
import glob
import json
import os
import threading

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CHOICES = ("yolov8", "yolov7-sam2")


def default_weights(model):
    """Same weights the framework uses: `weights` in config/detectors.yaml."""
    from spot.detection.detection_config import load_config
    return load_config()["weights"][model]


def run_yolov8(weights, images):
    from ultralytics import YOLO
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = YOLO(weights)
    model.to(device)
    out = {}
    for path, img in images:
        h, w = img.shape[:2]
        dets = []
        for r in model.predict(source=img, save=False, save_txt=False, stream=True, verbose=False):
            for j in range(r.boxes.cls.shape[0]):
                m = r.masks.data[j].cpu().numpy().astype(np.uint8)
                m = cv2.resize(m, (w, h))
                dets.append({
                    "class_id": int(r.boxes.cls[j]),
                    "class_name": r.names[int(r.boxes.cls[j])],
                    "score": float(r.boxes.conf[j]),
                    "bbox_xyxy": [float(v) for v in r.boxes.xyxy[j]],
                    "mask_area": int((m > 0).sum()),
                })
        out[os.path.basename(path)] = dets
    return out


def run_yolov7_sam2(weights, images):
    import sam2
    import yolov7
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":  # same as _setup_cuda_optimizations()
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    model = yolov7.load(weights).to(device) if device.type == "cuda" else yolov7.load(weights)
    root = os.path.dirname(os.path.dirname(sam2.__file__))
    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml", f"{root}/checkpoints/sam2.1_hiera_tiny.pt", device=device))

    out, err = {}, []

    def worker():  # mimics the rospy subscriber thread
        try:
            out["_autocast_in_worker_thread"] = bool(torch.is_autocast_enabled())
            for path, img in images:
                p = model(img).pred[0]
                dets = []
                if len(p):
                    box, conf, cat = p[:, :4], p[:, 4], p[:, 5]
                    predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    masks, _, _ = predictor.predict(point_coords=None, point_labels=None,
                                                    box=box.int(), multimask_output=False)
                    for i in range(len(box)):
                        m = masks[i]
                        m = m[0] if m.ndim == 3 else m
                        dets.append({
                            "class_id": int(cat[i]),
                            "class_name": model.names[int(cat[i])],
                            "score": float(conf[i]),
                            "bbox_xyxy": [float(v) for v in box[i]],
                            "mask_area": int((m > 0.5).sum()),
                        })
                out[os.path.basename(path)] = dets
        except Exception as e:  # surface errors from the thread
            err.append(e)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    if err:
        raise err[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_CHOICES)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--images", default=os.path.join(HERE, "images"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    weights = a.weights or default_weights(a.model)
    paths = sorted(glob.glob(os.path.join(a.images, "*.jpg")) + glob.glob(os.path.join(a.images, "*.png")))
    images = [(p, cv2.imread(p)) for p in paths]
    if not images:
        raise SystemExit(f"no images in {a.images}")

    res = run_yolov8(weights, images) if a.model == "yolov8" else run_yolov7_sam2(weights, images)
    res["_meta"] = {"model": a.model, "weights": weights, "torch": torch.__version__}

    out = a.out or os.path.join(HERE, "baseline", f"{a.model}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    for k, v in res.items():
        if not k.startswith("_"):
            print(f"{k}: {len(v)} detections " + ", ".join(f"{d['class_name']}:{d['score']:.2f}" for d in v))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
