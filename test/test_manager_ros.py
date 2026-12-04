#!/usr/bin/env python3
"""DetectorManager node check: topics + runtime switching through the node's
parameter services.

Uses its own topics (/test_image -> /test_yolo/*) so it does not disturb a
running system. Run after colcon build:

  source install/setup.bash
  python3 src/spot/test/test_manager_ros.py
"""

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.time import Time
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from spot.detection import Detection, DetectorBackend
from spot.detection.detection_manager import BACKEND_OPTIONS, BACKEND_WEIGHTS, BACKENDS, DetectorManager

HERE = os.path.dirname(os.path.abspath(__file__))
NODE = "test_detector_manager"
EVENTS = []  # (backend name, "load" | "unload")


class _Dummy(DetectorBackend):
    score = 0.6
    load_time = 0.0

    def load(self, weights=None, device=None, **opts):
        time.sleep(self.load_time)
        self.weights, self.loaded = weights or "builtin", True
        self.opts = opts
        self.class_names = {1: "dummy"}
        EVENTS.append((self.name, "load"))

    def infer(self, bgr, conf_threshold=0.25):
        m = np.zeros(bgr.shape[:2], bool)
        m[100:200, 100:300] = True
        d = Detection(1, self.score, (100.0, 100.0, 300.0, 200.0), "dummy", m)
        return [d] if d.score >= conf_threshold else []

    def unload(self):
        if self.loaded:
            EVENTS.append((self.name, "unload"))
        self.loaded = False


class DummyA(_Dummy):
    name = "dummy-a"


class DummySlow(_Dummy):
    name = "dummy-slow"
    score = 0.9
    load_time = 2.0


class DummyBroken(_Dummy):
    name = "dummy-broken"

    def load(self, weights=None, device=None, **opts):
        raise RuntimeError("simulated load failure")


# test-only backends, added to the manager's table next to yolov8 / yolov7-sam2
for _cls in (DummyA, DummySlow, DummyBroken):
    BACKENDS[_cls.name] = _cls
# as if config/detectors.yaml had `weights:` / `options:` for dummy-a
BACKEND_WEIGHTS["dummy-a"] = "/from/yaml/dummy.pt"
BACKEND_OPTIONS["dummy-a"] = {"flavor": "yaml", "size": 1}


class _FakeYOLOv7:
    names = ["person", "bus"]
    conf = 0.25

    def to(self, device):
        return self

    def __call__(self, img, size=640):   # autoShape.forward(imgs, size=640, ...)
        return mock.Mock(pred=[torch.tensor([[50., 400., 250., 900., 0.88, 0.]])])


class ManagerRosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.img = cv2.imread(os.path.join(HERE, "images", "bus.jpg"))
        cls.bridge = CvBridge()
        cls.msgs, cls.masks, cls.vis, cls.lock = [], [], [], threading.Lock()
        cls.sent_stamps = set()

        fd, cls.fake_v7_weights = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        cls.v7_patch = mock.patch("yolov7.load", side_effect=lambda *a, **k: _FakeYOLOv7())
        cls.v7_patch.start()

        # like `--ros-args -p detection_model:=dummy-a -p flavor:=launch` (flavor
        # overrides the yaml option)
        cls.mgr = DetectorManager(image_topic="/test_image", topic_prefix="/test_yolo", node_name=NODE,
                                  parameter_overrides=[Parameter("detection_model", value="dummy-a"),
                                                       Parameter("flavor", value="launch")])
        cls.io = rclpy.create_node("test_detector_io")
        cls.io.create_subscription(Detection2DArray, "/test_yolo/detection", cls._on_det, 50)
        cls.io.create_subscription(Image, "/test_yolo/mask", cls._on_mask, 5)
        cls.io.create_subscription(Image, "/test_yolo/visualization", cls.vis.append, 1)
        cls.pub = cls.io.create_publisher(Image, "/test_image", 1)
        cls.io.create_timer(0.1, cls._publish)
        cls.set_cli = cls.io.create_client(SetParametersAtomically, f"/{NODE}/set_parameters_atomically")
        cls.get_cli = cls.io.create_client(GetParameters, f"/{NODE}/get_parameters")

        # the manager spins alone and single-threaded, like in yolo_detector.py
        cls.spinners = []
        for node in (cls.mgr, cls.io):
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            thread = threading.Thread(target=executor.spin, daemon=True)
            thread.start()
            cls.spinners.append((executor, thread))
        assert cls.set_cli.wait_for_service(10) and cls.get_cli.wait_for_service(10)

    @classmethod
    def tearDownClass(cls):
        for executor, thread in cls.spinners:
            executor.shutdown()
            thread.join(5)
        cls.mgr.shutdown()
        cls.v7_patch.stop()
        os.unlink(cls.fake_v7_weights)
        rclpy.shutdown()

    @classmethod
    def _publish(cls):
        m = cls.bridge.cv2_to_imgmsg(cls.img, "bgr8")
        m.header.stamp = (cls.io.get_clock().now() - Duration(seconds=0.25)).to_msg()  # like spot_base
        cls.sent_stamps.add((m.header.stamp.sec, m.header.stamp.nanosec))
        cls.pub.publish(m)

    @classmethod
    def _on_det(cls, msg):
        with cls.lock:
            cls.msgs.append((time.time(), msg))

    @classmethod
    def _on_mask(cls, msg):
        with cls.lock:
            cls.masks.append(msg)

    # helpers ---------------------------------------------------------------

    def _call(self, client, request):
        future = client.call_async(request)
        deadline = time.time() + 10
        while not future.done() and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(future.done(), "parameter service did not answer")
        return future.result()

    def _set(self, **cfg):
        """One atomic update (like `ros2 param load`); returns the SetParametersResult."""
        params = [Parameter(k, value=v).to_parameter_msg() for k, v in cfg.items()]
        return self._call(self.set_cli, SetParametersAtomically.Request(parameters=params)).result

    def _get(self, name):
        value = self._call(self.get_cli, GetParameters.Request(names=[name])).values[0]
        return parameter_value_to_python(value)

    def _since(self, t0):
        with self.lock:
            return [m for t, m in self.msgs if t >= t0]

    def _wait_frame(self, frame_id, timeout=30.0, pred=lambda m: True):
        t0, deadline = time.time(), time.time() + timeout
        while time.time() < deadline:
            for m in self._since(t0):
                if m.header.frame_id == frame_id and pred(m):
                    return m
            time.sleep(0.05)
        seen = sorted({m.header.frame_id for m in self._since(t0)})
        self.fail(f"no {frame_id} message within {timeout}s (seen: {seen})")

    def _idle(self):
        self.assertTrue(self.mgr.wait_until_idle(60))

    # the scenario is one ordered test: each step depends on the previous state

    def test_runtime_switching(self):
        stamp_of = lambda m: (m.header.stamp.sec, m.header.stamp.nanosec)

        # 1. initial model from the launch parameter detection_model
        self.assertEqual(self.mgr.active_backends, ["dummy-a"])
        # weights from the yaml (runtime weights parameter empty), yaml options
        # merged with the parameter override
        active = self.mgr._active[0]
        self.assertEqual(active.weights, "/from/yaml/dummy.pt")
        self.assertEqual(active.opts["flavor"], "launch")
        self.assertEqual(active.opts["size"], 1)
        m = self._wait_frame("dummy_a_detections")
        self.assertEqual(len(m.detections), 1)
        # default: arrival time, not the image's own stamp
        self.assertFalse(self.mgr.use_image_stamp)
        self.assertNotIn(stamp_of(m), self.sent_stamps, "stamp must be the arrival time")
        age = (self.io.get_clock().now() - Time.from_msg(m.header.stamp)).nanoseconds * 1e-9
        self.assertTrue(0.0 <= age < 5.0, f"arrival stamp is {age:.2f}s old")
        self.assertEqual(m.detections[0].header.stamp, m.header.stamp)
        # detection_stamp:=image: the input image's own stamp is passed through
        self.mgr.use_image_stamp = True
        self._wait_frame("dummy_a_detections", pred=lambda m: stamp_of(m) in self.sent_stamps)
        self.mgr.use_image_stamp = False
        # the object's mask: its Detection2D.id is its pixel value in the mask image
        m = self._wait_frame("dummy_a_detections", pred=lambda m: any(
            k.header.stamp == m.header.stamp for k in self.masks))
        mask_msg = next(k for k in self.masks if k.header.stamp == m.header.stamp)
        self.assertEqual(mask_msg.encoding, "mono8")
        mask = self.bridge.imgmsg_to_cv2(mask_msg)
        self.assertEqual(mask.shape, self.img.shape[:2])
        self.assertEqual(int((mask == int(m.detections[0].id)).sum()), 100 * 200)
        self.assertEqual(int((mask > 0).sum()), 100 * 200)
        self.assertEqual(m.detections[0].results[0].hypothesis.class_id, "1")

        # 2. conf_threshold applies instantly, no reload
        n_events = len(EVENTS)
        self.assertTrue(self._set(conf_threshold=0.7).successful)
        self._wait_frame("dummy_a_detections", pred=lambda m: len(m.detections) == 0)
        self.assertTrue(self._set(conf_threshold=0.25).successful)
        self._wait_frame("dummy_a_detections", pred=lambda m: len(m.detections) == 1)
        self.assertEqual(len(EVENTS), n_events, "conf change must not reload the model")
        self.assertFalse(self._set(conf_threshold=1.5).successful, "outside the declared range")
        self.assertFalse(self._set(detection_stamp="image").successful, "launch-time parameter is read-only")

        # 3. background switch: old model keeps publishing while the new one loads
        t0 = time.time()
        self.assertTrue(self._set(detection_model="dummy-slow").successful)
        self.assertLess(time.time() - t0, 1.0, "the parameter call must not block on loading")
        self.assertEqual(self._get("detection_model"), "dummy-slow")
        self.assertTrue(self.mgr.is_loading)
        # 4. a second switch while loading is rejected
        res = self._set(detection_model="dummy-a")
        self.assertFalse(res.successful)
        self.assertIn("still loading", res.reason)
        self.assertEqual(self._get("detection_model"), "dummy-slow")
        self._wait_frame("dummy_a_detections", timeout=1.5)   # still served by old model
        self._idle()
        self._wait_frame("dummy_slow_detections")
        self.assertEqual(self.mgr.active_backends, ["dummy-slow"])
        self.assertIn(("dummy-a", "unload"), EVENTS)

        # 5. failed load keeps the old model and puts the parameter back
        self.assertTrue(self._set(detection_model="dummy-broken").successful)
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["dummy-slow"])
        time.sleep(0.5)
        self.assertEqual(self._get("detection_model"), "dummy-slow")
        self._wait_frame("dummy_slow_detections")

        # 6. unknown model name is rejected
        self.assertFalse(self._set(detection_model="no-such-model").successful)
        self.assertEqual(self._get("detection_model"), "dummy-slow")

        # 7. real YOLOv8 backend (untrained, from yaml: no weights/download needed)
        self.assertTrue(self._set(detection_model="yolov8", yolov8_weights="yolov8n-seg.yaml").successful)
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["yolov8"])
        self._wait_frame("yolov8_detections")

        # 8. missing weights file -> keep yolov8, put the weights parameter back
        self.assertTrue(self._set(yolov8_weights="/nonexistent/yolov8m-seg.pt").successful)
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["yolov8"])
        time.sleep(0.5)
        self.assertEqual(self._get("yolov8_weights"), "yolov8n-seg.yaml")

        # 9. YOLOv7+SAM2 backend (fake YOLOv7, real SAM2)
        with self.lock:
            self.masks.clear()
        self.assertTrue(self._set(detection_model="yolov7-sam2", yolov7_weights=self.fake_v7_weights).successful)
        self._idle()
        m = self._wait_frame("yolov7_sam2_detections", pred=lambda m: len(m.detections) == 1 and any(
            k.header.stamp == m.header.stamp for k in self.masks))
        mask = self.bridge.imgmsg_to_cv2(next(k for k in self.masks if k.header.stamp == m.header.stamp))
        self.assertEqual(mask.shape, self.img.shape[:2])
        self.assertGreater(int((mask == int(m.detections[0].id)).sum()), 1000, "SAM2 mask should not be empty")

        # 10. v7+v8: both publish to the same topic, told apart by frame_id
        self.assertTrue(self._set(detection_model="v7+v8").successful)
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["yolov8", "yolov7-sam2"])
        self._wait_frame("yolov8_detections")
        self._wait_frame("yolov7_sam2_detections")
        # visualization (bgr8) is published while subscribed
        self.vis.clear()
        deadline = time.time() + 10
        while not self.vis and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(self.vis, "no visualization image")
        self.assertEqual(self.bridge.imgmsg_to_cv2(self.vis[-1], "bgr8").shape, self.img.shape)

        # 11. GPU memory is released on switching (no growth over repeated swaps)
        if torch.cuda.is_available():
            self._set(detection_model="dummy-a")
            self._idle()
            base = torch.cuda.memory_allocated()
            for _ in range(3):
                self._set(detection_model="yolov7-sam2")
                self._idle()
                self._set(detection_model="yolov8")
                self._idle()
                self._set(detection_model="dummy-a")
                self._idle()
            grown = (torch.cuda.memory_allocated() - base) / 2 ** 20
            print(f"\nGPU memory after 3 swap cycles: {grown:+.1f} MiB vs start")
            self.assertLess(grown, 50.0, "GPU memory leaks across model swaps")


if __name__ == "__main__":
    unittest.main(verbosity=2)
