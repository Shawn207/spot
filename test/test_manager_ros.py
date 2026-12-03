#!/usr/bin/env python3
"""Steps 4-6 check: DetectorManager topics + runtime switching over ROS.

Needs a roscore. Uses its own topics (/test_image -> /test_yolo/*) so it does
not disturb a running system. Run inside the container (separate master port):

  source /root/spot_ws/devel/setup.bash
  export ROS_MASTER_URI=http://localhost:11391
  roscore -p 11391 &  sleep 3
  cd / && python3 /root/spot_ws/src/spot/test/test_manager_ros.py
"""

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np
import rospy
import torch
from cv_bridge import CvBridge
from dynamic_reconfigure.client import Client
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from spot.detection import Detection, DetectorBackend
from spot.detection.detection_manager import (BACKEND_OPTIONS, BACKEND_WEIGHTS, BACKENDS,
                                              DetectorManager, numpy_to_imgmsg)

HERE = os.path.dirname(os.path.abspath(__file__))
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
        rospy.init_node("test_detector_manager")
        rospy.set_param("~detection_model", "dummy-a")
        rospy.set_param("~flavor", "rosparam")  # overrides the yaml option
        cls.img = cv2.imread(os.path.join(HERE, "images", "bus.jpg"))
        cls.bridge = CvBridge()
        cls.msgs, cls.masks, cls.lock = [], [], threading.Lock()
        rospy.Subscriber("/test_yolo/detection", Detection2DArray, cls._on_det, queue_size=50)
        rospy.Subscriber("/test_yolo/mask", Image, cls._on_mask, queue_size=5)
        cls.pub = rospy.Publisher("/test_image", Image, queue_size=1)
        cls.sent_stamps = set()
        cls.stop = threading.Event()
        threading.Thread(target=cls._publish_loop, daemon=True).start()

        fd, cls.fake_v7_weights = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        cls.v7_patch = mock.patch("yolov7.load", side_effect=lambda *a, **k: _FakeYOLOv7())
        cls.v7_patch.start()

        cls.mgr = DetectorManager(image_topic="/test_image", topic_prefix="/test_yolo")
        cls.client = Client(rospy.get_name(), timeout=10)

    @classmethod
    def tearDownClass(cls):
        cls.stop.set()
        cls.mgr.shutdown()
        cls.v7_patch.stop()
        os.unlink(cls.fake_v7_weights)

    @classmethod
    def _publish_loop(cls):
        rate = rospy.Rate(10)
        while not cls.stop.is_set() and not rospy.is_shutdown():
            m = numpy_to_imgmsg(cls.img, "bgr8")
            m.header.stamp = rospy.Time.now() - rospy.Duration(0.25)  # like spot_base
            cls.sent_stamps.add(m.header.stamp)
            cls.pub.publish(m)
            rate.sleep()

    @classmethod
    def _on_det(cls, msg):
        with cls.lock:
            cls.msgs.append((time.time(), msg))

    @classmethod
    def _on_mask(cls, msg):
        with cls.lock:
            cls.masks.append(msg)

    # helpers ---------------------------------------------------------------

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

    def _set(self, **cfg):
        return self.client.update_configuration(cfg)

    def _idle(self):
        self.assertTrue(self.mgr.wait_until_idle(60))

    # the scenario is one ordered test: each step depends on the previous state

    def test_runtime_switching(self):
        # 1. initial model from rosparam (~detection_model)
        self.assertEqual(self.mgr.active_backends, ["dummy-a"])
        # weights from the yaml (runtime weights param empty), yaml options
        # merged with the rosparam override
        active = self.mgr._active[0]
        self.assertEqual(active.weights, "/from/yaml/dummy.pt")
        self.assertEqual(active.opts["flavor"], "rosparam")
        self.assertEqual(active.opts["size"], 1)
        m = self._wait_frame("dummy_a_detections")
        self.assertEqual(len(m.detections), 1)
        # default: arrival time, not the image's own stamp
        self.assertFalse(self.mgr.use_image_stamp)
        self.assertNotIn(m.header.stamp, self.sent_stamps, "stamp must be the arrival time")
        age = (rospy.Time.now() - m.header.stamp).to_sec()
        self.assertTrue(0.0 <= age < 5.0, f"arrival stamp is {age:.2f}s old")
        self.assertEqual(m.detections[0].header.stamp, m.header.stamp)
        # ~detection_stamp:=image: the input image's own stamp is passed through
        self.mgr.use_image_stamp = True
        self._wait_frame("dummy_a_detections", pred=lambda m: m.header.stamp in self.sent_stamps)
        self.mgr.use_image_stamp = False
        self.assertEqual(m.detections[0].source_img.encoding, "mono8")

        # 2. conf_threshold applies instantly, no reload
        n_events = len(EVENTS)
        self._set(conf_threshold=0.7)
        self._wait_frame("dummy_a_detections", pred=lambda m: len(m.detections) == 0)
        self._set(conf_threshold=0.25)
        self._wait_frame("dummy_a_detections", pred=lambda m: len(m.detections) == 1)
        self.assertEqual(len(EVENTS), n_events, "conf change must not reload the model")

        # 3. background switch: old model keeps publishing while the new one loads
        t0 = time.time()
        cfg = self._set(detection_model="dummy-slow")
        self.assertLess(time.time() - t0, 1.0, "reconfigure call must not block on loading")
        self.assertEqual(cfg["detection_model"], "dummy-slow")
        self.assertTrue(self.mgr.is_loading)
        # 4. a second switch while loading is rejected and reverted
        cfg = self._set(detection_model="dummy-a")
        self.assertEqual(cfg["detection_model"], "dummy-slow")
        self._wait_frame("dummy_a_detections", timeout=1.5)   # still served by old model
        self._idle()
        self._wait_frame("dummy_slow_detections")
        self.assertEqual(self.mgr.active_backends, ["dummy-slow"])
        self.assertIn(("dummy-a", "unload"), EVENTS)

        # 5. failed load keeps the old model and reverts the parameter
        self._set(detection_model="dummy-broken")
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["dummy-slow"])
        time.sleep(0.5)
        self.assertEqual(self.client.get_configuration(timeout=5)["detection_model"], "dummy-slow")
        self._wait_frame("dummy_slow_detections")

        # 6. unknown model name is rejected
        cfg = self._set(detection_model="no-such-model")
        self.assertEqual(cfg["detection_model"], "dummy-slow")

        # 7. real YOLOv8 backend (untrained, from yaml: no weights/download needed)
        self._set(detection_model="yolov8", yolov8_weights="yolov8n-seg.yaml")
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["yolov8"])
        self._wait_frame("yolov8_detections")

        # 8. missing weights file -> keep yolov8, revert weights
        self._set(yolov8_weights="/nonexistent/yolov8m-seg.pt")
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["yolov8"])
        time.sleep(0.5)
        self.assertEqual(self.client.get_configuration(timeout=5)["yolov8_weights"], "yolov8n-seg.yaml")

        # 9. YOLOv7+SAM2 backend (fake YOLOv7, real SAM2)
        self._set(detection_model="yolov7-sam2", yolov7_weights=self.fake_v7_weights)
        self._idle()
        m = self._wait_frame("yolov7_sam2_detections", pred=lambda m: len(m.detections) == 1)
        mask = self.bridge.imgmsg_to_cv2(m.detections[0].source_img)
        self.assertEqual(mask.shape, self.img.shape[:2])
        self.assertGreater(int((mask > 0).sum()), 1000, "SAM2 mask should not be empty")

        # 10. v7+v8: both publish to the same topic, told apart by frame_id
        self._set(detection_model="v7+v8")
        self._idle()
        self.assertEqual(self.mgr.active_backends, ["yolov8", "yolov7-sam2"])
        self._wait_frame("yolov8_detections")
        self._wait_frame("yolov7_sam2_detections")
        with self.lock:
            self.assertTrue(self.masks, "combined mask topic published")
        # visualization (bgr8, built without cv_bridge) round-trips through cv_bridge
        vis = rospy.wait_for_message("/test_yolo/visualization", Image, timeout=10)
        self.assertEqual(self.bridge.imgmsg_to_cv2(vis, "bgr8").shape, self.img.shape)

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
