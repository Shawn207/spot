#!/usr/bin/env python3
"""Step 1 check: interface, backend table and ROS conversion, using a dummy backend.

Needs no GPU and no weights. Run after colcon build:
  source install/setup.bash
  python3 src/spot/test/test_detection_interface.py
"""

import os
import unittest

import cv2
import numpy as np

from spot.detection import Detection, DetectorBackend

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")


class DummyBackend(DetectorBackend):
    """Returns one fixed box with a rectangular mask."""

    name = "dummy"
    default_weights = "dummy.pt"

    def load(self, weights=None, device=None, **opts):
        self.weights = self._resolve_weights(weights)
        self.device = device or "cpu"
        self.class_names = {0: "thing"}
        self.loaded = True

    def infer(self, bgr, conf_threshold=0.25):
        h, w = bgr.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        mask[10:50, 20:100] = True
        d = Detection(class_id=0, score=0.9, bbox_xyxy=(20.0, 10.0, 100.0, 50.0),
                      class_name="thing", mask=mask)
        return [d] if d.score >= conf_threshold else []

    def unload(self):
        self.loaded = False


class InterfaceTest(unittest.TestCase):
    def setUp(self):
        self.img = cv2.imread(os.path.join(IMG_DIR, "bus.jpg"))
        self.assertIsNotNone(self.img, "test/images/bus.jpg missing")

    def test_backend_table(self):
        from spot.detection import detection_manager as manager
        self.assertEqual(set(manager.BACKENDS) >= {"yolov8", "yolov7-sam2"}, True)
        with self.assertRaises(KeyError):
            manager.get_backend("no-such-backend")
        # every "module:Class" entry resolves to a DetectorBackend with the right name
        for name in ("yolov8", "yolov7-sam2"):
            cls = manager.get_backend(name)
            self.assertTrue(issubclass(cls, DetectorBackend))
            self.assertEqual(cls.name, name)
        # classes can be put into the table directly (used by the node test)
        manager.BACKENDS["dummy"] = DummyBackend
        try:
            self.assertIs(manager.get_backend("dummy"), DummyBackend)
        finally:
            del manager.BACKENDS["dummy"]

    def test_config_file(self):
        from spot.detection.detection_config import load_config
        cfg = load_config()  # the repo's config/detectors.yaml
        self.assertTrue(cfg["path"].endswith(os.path.join("config", "detectors.yaml")))
        self.assertEqual(cfg["default_model"], "yolov7-sam2")
        self.assertEqual(cfg["image_topic"], "/camera_insta")
        self.assertEqual(cfg["modes"]["v7+v8"], ["yolov8", "yolov7-sam2"])
        self.assertEqual(cfg["weights_param"], {"yolov8": "yolov8_weights",
                                                "yolov7-sam2": "yolov7_weights"})
        # relative weights paths resolve against the yaml's folder -> <pkg>/models
        pkg = os.path.dirname(os.path.dirname(cfg["path"]))
        self.assertEqual(cfg["weights"]["yolov8"], os.path.join(pkg, "models", "yolov8m-seg.pt"))
        self.assertEqual(cfg["weights"]["yolov7-sam2"], os.path.join(pkg, "models", "best.7.10.pt"))
        self.assertTrue(os.path.isfile(cfg["options"]["yolov7-sam2"]["sam2_checkpoint"]))
        self.assertEqual(cfg["options"]["yolov8"], {})

    def test_config_paths(self):
        import tempfile
        from spot.detection.detection_config import load_config
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "det.yaml")
            with open(p, "w") as f:
                f.write("backends:\n"
                        "  a: {class: 'm:A', weights: w/a.pt}\n"
                        "  b: {class: 'm:B', weights: /abs/b.pt}\n"
                        "  c: {class: 'm:C', weights: '~/c.pt', options: {k: 1}}\n"
                        "  d: {class: 'm:D', weights: '$SPOT_TEST_DIR/d.pt'}\n"
                        "modes: {a: [a]}\ndefault_model: a\n")
            os.environ["SPOT_TEST_DIR"] = "/env"
            try:
                cfg = load_config(p)
            finally:
                del os.environ["SPOT_TEST_DIR"]
        self.assertEqual(cfg["weights"]["a"], os.path.join(d, "w", "a.pt"))
        self.assertEqual(cfg["weights"]["b"], "/abs/b.pt")
        self.assertEqual(cfg["weights"]["c"], os.path.join(os.path.expanduser("~"), "c.pt"))
        self.assertEqual(cfg["weights"]["d"], "/env/d.pt")
        self.assertEqual(cfg["options"]["c"], {"k": 1})

    def test_inference_size(self):
        from spot.detection.detection_base import inference_size
        self.assertEqual(inference_size((1440, 1440, 3), 640), 640)    # one fisheye
        self.assertEqual(inference_size((1440, 2880, 3), 640), 1280)   # /camera_insta front|back
        self.assertEqual(inference_size((720, 1280, 3), 640), 640)     # 16:9 /spot_image
        self.assertEqual(inference_size((1440, 2880, 3), 1280), 2560)

    def test_config_validation(self):
        import tempfile
        from spot.detection.detection_config import DetectorConfigError, load_config
        good_backends = "backends:\n  a: {class: 'm:A', weights_param: a_weights}\n"
        cases = {
            "no backends": "modes: {a: [a]}\ndefault_model: a\n",
            "bad class": "backends:\n  a: {class: 'no_colon'}\nmodes: {a: [a]}\ndefault_model: a\n",
            "unknown backend in mode": good_backends + "modes: {x: [b]}\ndefault_model: x\n",
            "bad default": good_backends + "modes: {a: [a]}\ndefault_model: zzz\n",
            "empty weights": "backends:\n  a: {class: 'm:A', weights: ''}\nmodes: {a: [a]}\ndefault_model: a\n",
            "options not a mapping": "backends:\n  a: {class: 'm:A', options: [1]}\nmodes: {a: [a]}\ndefault_model: a\n",
            "weights inside options": "backends:\n  a: {class: 'm:A', options: {weights: x}}\nmodes: {a: [a]}\ndefault_model: a\n",
            "dup weights_param":"backends:\n  a: {class: 'm:A', weights_param: w}\n"
                                 "  b: {class: 'm:B', weights_param: w}\n"
                                 "modes: {a: [a]}\ndefault_model: a\n",
        }
        for label, text in cases.items():
            with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
                f.write(text)
                f.flush()
                with self.assertRaises(DetectorConfigError, msg=label):
                    load_config(f.name)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            f.write(good_backends + "modes: {a: a}\ndefault_model: a\n")
            f.flush()
            self.assertEqual(load_config(f.name)["modes"], {"a": ["a"]})
        with self.assertRaises(DetectorConfigError):
            load_config("/nonexistent/detectors.yaml")

    def test_config_env_override(self):
        import subprocess, sys, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            f.write("backends:\n  only: {class: 'm:A'}\nmodes: {solo: [only]}\ndefault_model: solo\n")
            f.flush()
            code = "from spot.detection import detection_manager as manager; print(sorted(manager.MODES), manager.DEFAULT_MODEL)"
            env = dict(os.environ, SPOT_DETECTOR_CONFIG=f.name)
            r = subprocess.run([sys.executable, "-c", code], cwd="/", env=env,
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "['solo'] solo")

    def test_lifecycle(self):
        b = DummyBackend()
        self.assertFalse(b.loaded)
        b.load()
        self.assertTrue(b.loaded)
        self.assertEqual(b.weights, "dummy.pt")
        self.assertEqual(len(b.infer(self.img, 0.5)), 1)
        self.assertEqual(len(b.infer(self.img, 0.95)), 0)
        b.unload()
        b.unload()  # idempotent
        self.assertFalse(b.loaded)

    def test_detection_geometry(self):
        d = Detection(class_id=1, score=0.5, bbox_xyxy=(10, 20, 30, 60))
        self.assertEqual(d.center, (20.0, 40.0))
        self.assertEqual(d.size, (20, 40))

    def test_ros_conversion(self):
        from builtin_interfaces.msg import Time
        from spot.detection import detection_manager as manager

        b = DummyBackend()
        b.load()
        dets = b.infer(self.img)
        header = manager.make_header(Time(sec=12, nanosec=34), "yolov7-sam2")
        self.assertEqual(header.frame_id, "yolov7_sam2_detections")

        arr = manager.to_detection2d_array(dets, header)
        self.assertEqual(len(arr.detections), 1)
        det = arr.detections[0]
        self.assertAlmostEqual(det.bbox.center.position.x, 60.0)
        self.assertAlmostEqual(det.bbox.center.position.y, 30.0)
        self.assertAlmostEqual(det.bbox.size_x, 80.0)
        self.assertAlmostEqual(det.bbox.size_y, 40.0)
        self.assertEqual(det.results[0].hypothesis.class_id, "0")
        self.assertAlmostEqual(det.results[0].hypothesis.score, 0.9, places=5)
        self.assertEqual(det.id, "1")

        # instance mask: pixel value = Detection2D.id
        mask = manager.instance_mask(dets, self.img.shape)
        self.assertEqual(mask.shape, self.img.shape[:2])
        self.assertEqual(int((mask == 1).sum()), 40 * 80)
        # a smaller object inside a bigger one stays visible; ids go on from first_id
        small = np.zeros(self.img.shape[:2], dtype=bool)
        small[20:30, 30:40] = True
        two = [Detection(0, 0.9, (30.0, 20.0, 40.0, 30.0), "thing", small)] + dets
        self.assertEqual([d.id for d in manager.to_detection2d_array(two, header, 5).detections], ["5", "6"])
        mask = manager.instance_mask(two, self.img.shape, 5)
        self.assertEqual(int((mask == 5).sum()), 10 * 10)
        self.assertEqual(int((mask == 6).sum()), 40 * 80 - 10 * 10)

        empty = manager.to_detection2d_array([], header)
        self.assertEqual(len(empty.detections), 0)
        self.assertEqual(empty.header.frame_id, "yolov7_sam2_detections")

        vis = manager.draw_visualization(self.img, dets)
        self.assertEqual(vis.shape, self.img.shape)
        self.assertFalse(np.array_equal(vis, self.img))

        # the images are published through cv_bridge: they must round-trip
        from cv_bridge import CvBridge
        b = CvBridge()
        vmsg = b.cv2_to_imgmsg(vis, "bgr8", header)
        self.assertTrue(np.array_equal(b.imgmsg_to_cv2(vmsg, "bgr8"), vis))
        mmsg = b.cv2_to_imgmsg(mask, "mono8", header)
        self.assertTrue(np.array_equal(b.imgmsg_to_cv2(mmsg, "mono8"), mask))

    def test_import_is_cheap(self):
        import subprocess, sys
        code = ("import sys, spot.detection, spot.detection.detection_manager; "
                "heavy = [m for m in ('torch', 'ultralytics', 'sam2', 'yolov7') if m in sys.modules]; "
                "print(heavy); sys.exit(1 if heavy else 0)")
        r = subprocess.run([sys.executable, "-c", code], cwd="/", capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"heavy modules imported: {r.stdout}{r.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
