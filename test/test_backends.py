#!/usr/bin/env python3
"""Steps 2/3 check: the YOLOv8 and YOLOv7+SAM2 backends.

Runs without roscore. Without real weights:
  * yolov8 uses an UNTRAINED model built from yolov8n-seg.yaml (no download)
    to check load/infer/unload, output format and mask size;
  * yolov7-sam2 uses a fake YOLOv7 that returns fixed boxes, with the REAL
    SAM2 tiny checkpoint producing the masks.
When models/yolov8m-seg.pt or models/best.7.10.pt exist AND a baseline JSON
was recorded with test/record_baseline.py, results are compared to it.

  source /root/spot_ws/devel/setup.bash
  cd / && python3 /root/spot_ws/src/spot/test/test_backends.py
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import torch

from spot.detection.detection_base import Detection, MODELS_DIR
from spot.detection.detection_manager import get_backend

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "images")
BASELINE_DIR = os.path.join(HERE, "baseline")
BOX_TOL_PX = 2.0


def _images():
    return {f: cv2.imread(os.path.join(IMG_DIR, f)) for f in sorted(os.listdir(IMG_DIR))
            if f.endswith((".jpg", ".png"))}


def _check_dets(tc, dets, img):
    h, w = img.shape[:2]
    for d in dets:
        tc.assertIsInstance(d, Detection)
        x1, y1, x2, y2 = d.bbox_xyxy
        tc.assertLessEqual(x1, x2)
        tc.assertLessEqual(y1, y2)
        tc.assertTrue(0.0 <= d.score <= 1.0)
        if d.mask is not None:
            tc.assertEqual(d.mask.shape, (h, w))
            tc.assertEqual(d.mask.dtype, bool)


def _compare_to_baseline(tc, name, backend, imgs):
    path = os.path.join(BASELINE_DIR, f"{name}.json")
    if not os.path.isfile(path):
        tc.skipTest(f"no baseline {path}; run test/record_baseline.py --model {name}")
    base = json.load(open(path))
    for fname, img in imgs.items():
        want = base.get(fname)
        if want is None:
            continue
        got = sorted(backend.infer(img), key=lambda d: -d.score)
        want = sorted(want, key=lambda d: -d["score"])
        tc.assertEqual(len(got), len(want), f"{fname}: detection count differs")
        for g, b in zip(got, want):
            tc.assertEqual(g.class_id, b["class_id"], fname)
            np.testing.assert_allclose(g.bbox_xyxy, b["bbox_xyxy"], atol=BOX_TOL_PX, err_msg=fname)
            tc.assertAlmostEqual(g.score, b["score"], delta=0.02, msg=fname)
            if g.mask is not None and b.get("mask_area"):
                ratio = g.mask.sum() / max(b["mask_area"], 1)
                tc.assertTrue(0.8 < ratio < 1.25, f"{fname}: mask area ratio {ratio:.2f}")


class YOLOv8BackendTest(unittest.TestCase):
    def test_missing_weights_fail_fast(self):
        b = get_backend("yolov8")()
        with self.assertRaises(FileNotFoundError):
            b.load("/nonexistent/yolov8m-seg.pt")
        self.assertFalse(b.loaded)

    def test_untrained_pipeline(self):
        imgs = _images()
        b = get_backend("yolov8")()
        b.load("yolov8n-seg.yaml")
        self.assertTrue(b.loaded)
        self.assertEqual(len(b.class_names), 80)
        for img in imgs.values():
            _check_dets(self, b.infer(img, conf_threshold=0.0001), img)
            self.assertEqual(b.infer(img, conf_threshold=0.9999), [])
        b.unload()
        self.assertIsNone(b.model)

    @unittest.skipUnless(os.path.isfile(f"{MODELS_DIR}/yolov8m-seg.pt"), "yolov8m-seg.pt not present")
    def test_real_weights_vs_baseline(self):
        b = get_backend("yolov8")()
        b.load()
        try:
            _compare_to_baseline(self, "yolov8", b, _images())
        finally:
            b.unload()


class _FakeYOLOv7:
    """Mimics yolov7detect's autoShape model: model(img).pred[0] = Nx6 tensor."""

    names = ["person", "bus"]

    def __init__(self):
        self.conf = 0.25
        self.calls = 0

    def to(self, device):
        return self

    def __call__(self, img, size=640):   # autoShape.forward(imgs, size=640, ...)
        self.calls += 1
        self.last_size = size
        pred = torch.tensor([[50., 400., 250., 900., 0.88, 0.],    # x1 y1 x2 y2 conf cls
                             [20., 230., 800., 750., 0.30, 1.]])
        pred = pred[pred[:, 4] >= self.conf]
        return mock.Mock(pred=[pred])


class YOLOv7SAM2BackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fd, cls.fake_weights = tempfile.mkstemp(suffix=".pt")
        os.close(fd)

    @classmethod
    def tearDownClass(cls):
        os.unlink(cls.fake_weights)

    def test_missing_weights_fail_fast(self):
        b = get_backend("yolov7-sam2")()
        with mock.patch("yolov7.load") as load:
            with self.assertRaises(FileNotFoundError):
                b.load("/nonexistent/best.7.10.pt")
            load.assert_not_called()  # never reaches the downloading loader
        self.assertFalse(b.loaded)

    def _load_fake(self, **opts):
        fake = _FakeYOLOv7()
        b = get_backend("yolov7-sam2")()
        with mock.patch("yolov7.load", return_value=fake):
            b.load(self.fake_weights, **opts)
        return b, fake

    def test_fake_yolo_real_sam2(self):
        imgs = _images()
        img = imgs["bus.jpg"]
        b, fake = self._load_fake()
        self.assertEqual(b.class_names, {0: "person", 1: "bus"})

        dets = b.infer(img, conf_threshold=0.25)
        self.assertEqual(fake.last_size, 640)       # one view -> default size
        self.assertEqual([d.class_id for d in dets], [0, 1])
        self.assertEqual(dets[0].class_name, "person")
        # two views side by side (like /camera_insta) -> twice the inference size
        side = min(img.shape[:2])
        sq = img[:side, :side]
        b.infer(np.hstack((sq, sq)), conf_threshold=0.25)
        self.assertEqual(fake.last_size, 1280)
        _check_dets(self, dets, img)
        for d in dets:
            self.assertIsNotNone(d.mask)
            area = d.mask.sum()
            x1, y1, x2, y2 = d.bbox_xyxy
            self.assertGreater(area, 0.05 * (x2 - x1) * (y2 - y1), "SAM2 mask nearly empty")
            ys, xs = np.nonzero(d.mask)  # mask should mostly lie inside its box
            inside = ((xs >= x1 - 5) & (xs <= x2 + 5) & (ys >= y1 - 5) & (ys <= y2 + 5)).mean()
            self.assertGreater(inside, 0.9)

        # conf threshold is forwarded to the model (single box -> (1,H,W) path)
        one = b.infer(img, conf_threshold=0.5)
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0].mask.shape, img.shape[:2])
        self.assertEqual(b.infer(img, conf_threshold=0.95), [])
        b.unload()
        self.assertIsNone(b.sam2_predictor)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_bf16_option_close_to_fp32(self):
        img = _images()["bus.jpg"]
        b32, _ = self._load_fake(sam2_bf16=False)
        m32 = [d.mask for d in b32.infer(img)]
        b32.unload()
        b16, _ = self._load_fake(sam2_bf16=True)
        self.assertTrue(b16.sam2_bf16)
        m16 = [d.mask for d in b16.infer(img)]
        b16.unload()
        for a, c in zip(m32, m16):
            iou = (a & c).sum() / max((a | c).sum(), 1)
            self.assertGreater(iou, 0.9, f"bf16 vs fp32 mask IoU {iou:.3f}")

    @unittest.skipUnless(os.path.isfile(f"{MODELS_DIR}/best.7.10.pt"), "best.7.10.pt not present")
    def test_real_weights_vs_baseline(self):
        b = get_backend("yolov7-sam2")()
        b.load()
        try:
            _compare_to_baseline(self, "yolov7-sam2", b, _images())
        finally:
            b.unload()


if __name__ == "__main__":
    unittest.main(verbosity=2)
