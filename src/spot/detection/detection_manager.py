"""DetectorManager: one image subscriber, one set of output topics, and
runtime switching of detector backends / weights via dynamic_reconfigure.

Input: ONE sensor_msgs/Image topic, `image_topic` in config/detectors.yaml
(/camera_insta = insta360 front|back image stitched by the camera driver).

Topics (prefix configurable, default /yolo):
  <prefix>/detection      vision_msgs/Detection2DArray, one per backend per
                          image; header.frame_id = "<backend>_detections"
                          ("yolov8_detections", "yolov7_sam2_detections"),
                          header.stamp = arrival time of the input image
                          (rosparam ~detection_stamp:=image: the image's own
                          stamp; the insta360 stamps can be far off ROS time)
  <prefix>/mask           mono8 union of all masks of the frame
  <prefix>/visualization  annotated BGR image (only built when subscribed)

Switching model or weights: the new backend(s) load in a background thread
while the old one keeps publishing; on success they are swapped in under a
lock (at most one inference of delay) and the old ones are unloaded. On
failure the old model stays and the parameters are reverted.

The bottom of this file also holds the Detection list -> ROS message /
visualization helpers (formerly ros_convert.py).
"""

import importlib
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Type, Union

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from spot.detection.detection_base import Detection, DetectorBackend
from spot.detection.detection_config import load_config

# Backend table, modes and default model come from config/detectors.yaml.
CONFIG = load_config()
# backend name -> "module:Class" (replaced by the class after first use, so
# the node does not import torch/ultralytics/SAM2 for a backend it never runs)
BACKENDS: Dict[str, Union[str, Type[DetectorBackend]]] = dict(CONFIG["backends"])
# detection_model value -> backends it runs. A single backend name from
# BACKENDS is also accepted on its own.
MODES: Dict[str, List[str]] = CONFIG["modes"]
# backend name -> dynamic_reconfigure field holding its weights
WEIGHTS_PARAM: Dict[str, str] = CONFIG["weights_param"]
# backend name -> weights path from the yaml (absolute; used when the
# runtime weights parameter is empty)
BACKEND_WEIGHTS: Dict[str, str] = CONFIG["weights"]
# backend name -> extra load() keyword arguments from the yaml
BACKEND_OPTIONS: Dict[str, dict] = CONFIG["options"]
DEFAULT_MODEL: str = CONFIG["default_model"]


def get_backend(name: str) -> Type[DetectorBackend]:
    """Backend class for `name` (imports its module on first use)."""
    try:
        entry = BACKENDS[name]
    except KeyError:
        raise KeyError(f"unknown detector backend {name!r}; available: {sorted(BACKENDS)}") from None
    if isinstance(entry, str):
        module, cls_name = entry.split(":")
        entry = BACKENDS[name] = getattr(importlib.import_module(module), cls_name)
    if not (isinstance(entry, type) and issubclass(entry, DetectorBackend)):
        raise TypeError(f"backend {name!r} ({entry!r}) is not a DetectorBackend subclass")
    entry.name = name  # used as header.frame_id prefix
    return entry

# (mode, ((backend, weights), ...)) - what is (or should be) loaded
Spec = Tuple[str, Tuple[Tuple[str, str], ...]]


class DetectorManager:
    def __init__(self, image_topic: Optional[str] = None, topic_prefix: str = "/yolo",
                 param_ns: str = "~", use_reconfigure: bool = True) -> None:
        self._ns = param_ns
        self._bridge = CvBridge()
        self._lock = threading.Lock()          # guards _active and inference
        self._active: List[DetectorBackend] = []
        self._active_spec: Optional[Spec] = None
        self._loading_spec: Optional[Spec] = None
        self._loader: Optional[threading.Thread] = None
        self._server = None
        self._started = False                  # first reconfigure call = startup

        p = lambda name, default: rospy.get_param(param_ns + name, default)
        # load-time options for every backend (not runtime-tunable)
        self._load_opts = {
            "device": p("detector_device", "") or None,
            "allow_download": bool(p("allow_weight_download", False)),
        }
        self.image_topic = image_topic or CONFIG["image_topic"]  # argument: tests only
        # stamp of the published messages: arrival time unless ~detection_stamp:=image
        self.use_image_stamp = str(p("detection_stamp", "now")).lower() == "image"
        # runtime-tunable (also exposed through dynamic_reconfigure)
        self.conf_threshold = float(p("conf_threshold", 0.25))
        self.publish_visualization = bool(p("publish_visualization", True))

        self.detect_pub = rospy.Publisher(topic_prefix + "/detection", Detection2DArray, queue_size=10)
        self.mask_pub = rospy.Publisher(topic_prefix + "/mask", Image, queue_size=10)
        self.vis_pub = rospy.Publisher(topic_prefix + "/visualization", Image, queue_size=10)

        rospy.loginfo(f"[detector] config {CONFIG['path']}: modes {sorted(MODES)}; "
                      f"image topic {self.image_topic}")
        if use_reconfigure:
            from dynamic_reconfigure.server import Server
            from spot.cfg import DetectorConfig
            # The Server reads initial values from the parameter server and
            # calls _on_reconfigure once immediately -> initial (blocking) load.
            self._server = Server(DetectorConfig, self._on_reconfigure, namespace=param_ns)
        else:
            cfg = {"detection_model": p("detection_model", DEFAULT_MODEL)}
            cfg.update({wp: p(wp, "") for wp in WEIGHTS_PARAM.values()})
            spec = self._spec_from(cfg)
            if spec is not None:
                self._load_and_swap(spec)

        # queue_size=1: always process the newest frame. buff_size must hold one
        # whole message or rospy lags behind (2880x1440 bgr8 is 12.4 MB).
        self._sub = rospy.Subscriber(self.image_topic, Image, self._image_cb,
                                     queue_size=1, buff_size=2 ** 25)

    # ------------------------------------------------------------------ state

    @property
    def active_backends(self) -> List[str]:
        return [b.name for b in self._active]

    @property
    def is_loading(self) -> bool:
        return self._loading_spec is not None

    def wait_until_idle(self, timeout: Optional[float] = None) -> bool:
        t = self._loader
        if t is not None:
            t.join(timeout)
        return not self.is_loading

    # -------------------------------------------------------- reconfiguration

    def _spec_from(self, cfg) -> Optional[Spec]:
        mode = cfg["detection_model"]
        names = MODES.get(mode)
        if names is None and mode in BACKENDS:
            names = [mode]
        if names is None:
            rospy.logerr(f"[detector] unknown detection_model {mode!r}; valid: "
                         f"{sorted(set(MODES) | set(BACKENDS))}")
            return None
        return mode, tuple((n, str(cfg.get(WEIGHTS_PARAM.get(n, ""), "") or "")) for n in names)

    @staticmethod
    def _spec_to_cfg(spec: Spec) -> dict:
        cfg = {"detection_model": spec[0]}
        for name, weights in spec[1]:
            if name in WEIGHTS_PARAM:
                cfg[WEIGHTS_PARAM[name]] = weights
        return cfg

    def _on_reconfigure(self, config, level):
        self.conf_threshold = float(config.conf_threshold)
        self.publish_visualization = bool(config.publish_visualization)

        first_call, self._started = not self._started, True
        spec = self._spec_from(config)
        if spec is None:  # invalid model name: keep / fall back
            fallback = self._loading_spec or self._active_spec
            if fallback is None:
                rospy.logwarn(f"[detector] falling back to {DEFAULT_MODEL}")
                config.detection_model = DEFAULT_MODEL
                spec = self._spec_from(config)
            else:
                for k, v in self._spec_to_cfg(fallback).items():
                    setattr(config, k, v)
                return config

        if spec == self._loading_spec:
            return config                     # already loading exactly this
        if self.is_loading:
            # Reject anything else (even "switch back to the active model"),
            # otherwise the parameters would disagree with what ends up loaded.
            rospy.logwarn(f"[detector] still loading {self._loading_spec[0]!r}; "
                          f"ignoring switch to {spec[0]!r} - try again when done")
            for k, v in self._spec_to_cfg(self._loading_spec).items():
                setattr(config, k, v)
            return config
        if spec == self._active_spec:
            return config                     # nothing to (re)load

        self._loading_spec = spec
        if first_call:
            # startup: block like the old code did, but never crash the node
            self._load_and_swap(spec)
        else:
            self._loader = threading.Thread(target=self._load_and_swap, args=(spec,),
                                            name="detector-loader", daemon=True)
            self._loader.start()
        return config

    def _backend_options(self, name: str) -> dict:
        """yaml `options` of the backend; a rosparam with the same name
        (e.g. _sam2_bf16:=true) overrides the yaml value."""
        opts = dict(BACKEND_OPTIONS.get(name, {}))
        for key in opts:
            if rospy.has_param(self._ns + key):
                opts[key] = rospy.get_param(self._ns + key)
        return opts

    def _load_and_swap(self, spec: Spec) -> None:
        self._loading_spec = spec
        mode, parts = spec
        new: List[DetectorBackend] = []
        try:
            for name, weights in parts:
                b = get_backend(name)()
                # runtime parameter > yaml `weights` > backend built-in default
                path = weights or BACKEND_WEIGHTS.get(name) or b.default_weights
                rospy.loginfo(f"[detector] loading {name} ({path}) ...")
                b.load(path, **self._load_opts, **self._backend_options(name))
                new.append(b)
        except Exception as e:  # keep the old model on any failure
            for b in new:
                b.unload()
            old = self._active_spec
            rospy.logerr(f"[detector] failed to load {mode!r}: {e}. "
                         + (f"Keeping {old[0]!r}." if old else "No detector is running."))
            self._loading_spec = None
            if old is not None and self._server is not None:
                # reflect the revert in rqt_reconfigure / dynparam
                self._server.update_configuration(self._spec_to_cfg(old))
            return

        with self._lock:
            old_backends, self._active = self._active, new
            self._active_spec = spec
        self._loading_spec = None
        for b in old_backends:   # no inference can be using them any more
            b.unload()
        rospy.loginfo(f"[detector] active: {mode!r} -> {[f'{b.name}:{b.weights}' for b in new]}")

    # --------------------------------------------------------------- runtime

    def _image_cb(self, msg: Image) -> None:
        arrival = rospy.Time.now()  # before conversion / inference
        if not self._active:
            return
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr_throttle(5, f"[detector] cv_bridge: {e}")
            return
        use_image_stamp = self.use_image_stamp and not msg.header.stamp.is_zero()
        stamp = msg.header.stamp if use_image_stamp else arrival

        results = []
        with self._lock:
            conf = self.conf_threshold
            for b in self._active:
                try:
                    results.append((b, b.infer(bgr, conf)))
                except Exception as e:
                    rospy.logerr_throttle(5, f"[detector] {b.name} inference failed: {e}")

        all_dets = []
        for b, dets in results:
            self.detect_pub.publish(to_detection2d_array(dets, make_header(stamp, b.name)))
            all_dets.extend(dets)
        if not results:
            return
        tag = "+".join(b.name for b, _ in results)
        header = make_header(stamp, tag)
        if self.mask_pub.get_num_connections() > 0:
            self.mask_pub.publish(combined_mask_msg(all_dets, bgr.shape, header))
        if self.publish_visualization and self.vis_pub.get_num_connections() > 0:
            names = {}
            for b, _ in results:
                names.update(b.class_names)
            vis = draw_visualization(bgr, all_dets, names)
            self.vis_pub.publish(numpy_to_imgmsg(vis, "bgr8", header))

    def shutdown(self) -> None:
        self._sub.unregister()
        self.wait_until_idle(10.0)
        with self._lock:
            old, self._active = self._active, []
        for b in old:
            b.unload()


# Detection list -> ROS messages and visualization image
# (formerly ros_convert.py; merges the conversion code that used to be
# duplicated in spot_base.yolo_seg and yolov7_sam2_node)
_CHANNELS = {"mono8": 1, "bgr8": 3, "rgb8": 3}


def numpy_to_imgmsg(arr: np.ndarray, encoding: str, header: Optional[Header] = None) -> Image:
    """uint8 numpy image -> sensor_msgs/Image without cv_bridge.

    cv_bridge.cv2_to_imgmsg() breaks for 3-channel images when pip's
    opencv-python 5.x is installed (OpenCV 5 renumbered CV_8UC3 16 -> 64,
    while ROS Noetic's cv_bridge is built against OpenCV 4).
    """
    ch = _CHANNELS[encoding]
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim != (2 if ch == 1 else 3) or (ch == 3 and arr.shape[2] != 3):
        raise ValueError(f"array of shape {arr.shape} does not match encoding {encoding}")
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = arr.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = msg.width * ch
    msg.data = arr.tobytes()
    return msg


def to_detection2d_array(dets: Sequence[Detection], header: Header,
                         attach_masks: bool = True) -> Detection2DArray:
    """Same layout both old detectors published: one Detection2D per object,
    bbox center/size in original pixels, one hypothesis (id, score), and the
    per-object mono8 mask in source_img."""
    msg = Detection2DArray()
    msg.header = header
    for d in dets:
        det = Detection2D()
        det.header = header
        cx, cy = d.center
        w, h = d.size
        det.bbox.center.x = float(cx)
        det.bbox.center.y = float(cy)
        det.bbox.size_x = float(w)
        det.bbox.size_y = float(h)
        hyp = ObjectHypothesisWithPose()
        hyp.id = int(d.class_id)
        hyp.score = float(d.score)
        det.results.append(hyp)
        if attach_masks and d.mask is not None:
            det.source_img = numpy_to_imgmsg(d.mask.astype(np.uint8) * 255, "mono8", header)
        msg.detections.append(det)
    return msg


def combined_mask(dets: Sequence[Detection], shape_hw) -> np.ndarray:
    """Union of all masks as a 0/255 uint8 image (the old /.../mask topic)."""
    out = np.zeros(tuple(shape_hw[:2]), dtype=bool)
    for d in dets:
        if d.mask is not None:
            out |= d.mask.astype(bool)
    return out.astype(np.uint8) * 255


def combined_mask_msg(dets: Sequence[Detection], shape_hw, header: Header):
    return numpy_to_imgmsg(combined_mask(dets, shape_hw), "mono8", header)


def _color_for(class_id: int):
    # deterministic per class (the old v7 code used random colors per frame)
    rng = np.random.RandomState(class_id * 7919 + 17)
    return tuple(int(c) for c in rng.randint(64, 256, size=3))


def draw_visualization(bgr: np.ndarray, dets: Sequence[Detection],
                       class_names: Optional[Dict[int, str]] = None,
                       mask_alpha: float = 0.5) -> np.ndarray:
    """Mask overlay + boxes + "name score%" labels. Returns a new BGR image."""
    img = bgr.copy()
    for d in dets:
        if d.mask is None:
            continue
        color = np.array(_color_for(d.class_id), dtype=np.float32)
        m = d.mask.astype(bool)
        img[m] = (img[m] * (1 - mask_alpha) + color * mask_alpha).astype(np.uint8)
    for d in dets:
        color = _color_for(d.class_id)
        x1, y1, x2, y2 = (int(round(v)) for v in d.bbox_xyxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
        name = d.class_name or (class_names or {}).get(d.class_id, str(d.class_id))
        label = f"{name} {d.score * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(y1, th + 4)
        cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 2, y_text), color, -1)
        cv2.putText(img, label, (x1 + 1, y_text - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, lineType=cv2.LINE_AA)
    return img


def make_header(stamp, backend_name: str) -> Header:
    """frame_id convention kept from the old code: '<backend>_detections'."""
    h = Header()
    h.stamp = stamp
    h.frame_id = f"{backend_name.replace('-', '_')}_detections"
    return h
