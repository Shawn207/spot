"""DetectorManager: the detector node. One image subscription, one set of
output topics, and runtime switching of detector backends / weights through
node parameters.

Input: ONE sensor_msgs/Image topic, `image_topic` in config/detectors.yaml
(/camera_insta = insta360 front|back image stitched by the camera driver).

Topics (prefix: parameter topic_prefix, default /yolo):
  <prefix>/detection      vision_msgs/Detection2DArray, one per backend per
                          image; header.frame_id = "<backend>_detections"
                          ("yolov8_detections", "yolov7_sam2_detections"),
                          header.stamp = arrival time of the input image
                          (-p detection_stamp:=image: the image's own stamp;
                          the insta360 stamps can be far off ROS time)
  <prefix>/mask           mono8 instance mask of the frame, same stamp: pixel
                          value = Detection2D.id of the object, 0 = background
                          (ROS 2 vision_msgs has no per-detection source_img)
  <prefix>/visualization  annotated BGR image
(mask and visualization are only built while subscribed)

Switching model or weights (ros2 param set / rqt_reconfigure): the new
backend(s) load in a background thread while the old one keeps publishing; on
success they are swapped in under a lock (at most one inference of delay) and
the old ones are unloaded. On failure the old model stays and the parameters
are put back. An unknown model, or a switch requested while another one is
still loading, is rejected.

The bottom of this file also holds the Detection list -> ROS message /
visualization helpers.
"""

import importlib
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Type, Union

import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import FloatingPointRange, ParameterDescriptor, SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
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
# backend name -> node parameter holding its weights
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


class DetectorManager(Node):
    def __init__(self, image_topic: Optional[str] = None, topic_prefix: Optional[str] = None,
                 node_name: str = "yolo_detector", **node_kwargs) -> None:
        super().__init__(node_name, **node_kwargs)
        self._bridge = CvBridge()
        self._lock = threading.Lock()          # guards _active and inference
        self._active: List[DetectorBackend] = []
        self._active_spec: Optional[Spec] = None
        self._loading_spec: Optional[Spec] = None
        self._loader: Optional[threading.Thread] = None
        log = self.get_logger()

        def p(name, default, description="", read_only=False, **kw):
            return self.declare_parameter(name, default, ParameterDescriptor(
                description=description, read_only=read_only, **kw)).value

        # launch-time parameters (read-only afterwards)
        self._load_opts = {   # load() arguments for every backend
            "device": p("detector_device", "", "torch device, empty = cuda:0 if available", True) or None,
            "allow_download": p("allow_weight_download", False, "let the library download missing weights", True),
        }
        self.image_topic = image_topic or CONFIG["image_topic"]  # argument: tests only
        topic_prefix = topic_prefix or p("topic_prefix", "/yolo", "prefix of the output topics", True)
        # stamp of the published messages: arrival time unless detection_stamp:=image
        self.use_image_stamp = p("detection_stamp", "now", "'now' (arrival time) or 'image'", True).lower() == "image"
        # yaml `options` of the backends; -p <option>:=<value> overrides the yaml value
        for opts in BACKEND_OPTIONS.values():
            for key, value in opts.items():
                if not self.has_parameter(key):
                    p(key, value, "backend load() option from config/detectors.yaml", True)

        # runtime-tunable parameters
        valid = sorted(set(MODES) | set(BACKENDS))
        p("detection_model", DEFAULT_MODEL, f"Backend(s) to run, one of {valid}; switching reloads in the background")
        for name, wp in WEIGHTS_PARAM.items():
            p(wp, "", f"{name} weights path (empty = 'weights' in config/detectors.yaml: "
                      f"{BACKEND_WEIGHTS.get(name, 'backend default')})")
        self.conf_threshold = p("conf_threshold", 0.25, "Minimum detection confidence (applied instantly)",
                                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.0)])
        self.publish_visualization = p("publish_visualization", True,
                                       "Publish the annotated image (only if subscribed)")

        self.detect_pub = self.create_publisher(Detection2DArray, topic_prefix + "/detection", 10)
        # depth 1 for the images: only the newest one is of interest (up to 12 MB each)
        self.mask_pub = self.create_publisher(Image, topic_prefix + "/mask", 1)
        self.vis_pub = self.create_publisher(Image, topic_prefix + "/visualization", 1)

        log.info(f"config {CONFIG['path']}: modes {sorted(MODES)}; image topic {self.image_topic}")
        spec = self._spec_from()
        if spec is None:
            log.error(f"unknown detection_model {self.get_parameter('detection_model').value!r}; "
                      f"valid: {valid}. Falling back to {DEFAULT_MODEL}")
            self.set_parameters([Parameter("detection_model", value=DEFAULT_MODEL)])
            spec = self._spec_from()
        self._load_and_swap(spec)  # startup: blocks, but never crashes the node
        self.add_on_set_parameters_callback(self._on_set_parameters)

        # depth 1: always process the newest frame. Best effort also matches
        # reliable publishers (the camera driver) and never holds them back.
        self._sub = self.create_subscription(
            Image, self.image_topic, self._image_cb,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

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

    def _spec_from(self, params: Sequence[Parameter] = ()) -> Optional[Spec]:
        """Spec for the node parameters with `params` (about to be set) applied
        on top; None for an unknown detection_model."""
        cfg = {n: self.get_parameter(n).value for n in ("detection_model", *WEIGHTS_PARAM.values())}
        cfg.update({q.name: q.value for q in params if q.name in cfg})
        mode = cfg["detection_model"]
        names = MODES.get(mode) or ([mode] if mode in BACKENDS else None)
        if names is None:
            return None
        return mode, tuple((n, cfg.get(WEIGHTS_PARAM.get(n, ""), "")) for n in names)

    @staticmethod
    def _spec_to_params(spec: Spec) -> List[Parameter]:
        return [Parameter("detection_model", value=spec[0])] + [
            Parameter(WEIGHTS_PARAM[name], value=weights) for name, weights in spec[1] if name in WEIGHTS_PARAM]

    def _on_set_parameters(self, params: List[Parameter]) -> SetParametersResult:
        spec = self._spec_from(params)
        if spec is None:
            return SetParametersResult(successful=False, reason=(
                f"unknown detection_model; valid: {sorted(set(MODES) | set(BACKENDS))}"))
        if spec != (self._loading_spec or self._active_spec):
            if self.is_loading:
                # Reject anything else (even "switch back to the active model"),
                # otherwise the parameters would disagree with what ends up loaded.
                return SetParametersResult(successful=False, reason=(
                    f"still loading {self._loading_spec[0]!r} - try again when done"))
            self._loading_spec = spec
            self._loader = threading.Thread(target=self._load_and_swap, args=(spec,),
                                            name="detector-loader", daemon=True)
            self._loader.start()
        for q in params:
            if q.name == "conf_threshold":
                self.conf_threshold = float(q.value)
            elif q.name == "publish_visualization":
                self.publish_visualization = bool(q.value)
        return SetParametersResult(successful=True)

    def _backend_options(self, name: str) -> dict:
        """yaml `options` of the backend; a parameter of the same name
        (e.g. -p sam2_bf16:=true) overrides the yaml value."""
        return {key: self.get_parameter(key).value for key in BACKEND_OPTIONS.get(name, {})}

    def _load_and_swap(self, spec: Spec) -> None:
        log = self.get_logger()
        self._loading_spec = spec
        mode, parts = spec
        new: List[DetectorBackend] = []
        try:
            for name, weights in parts:
                b = get_backend(name)()
                # runtime parameter > yaml `weights` > backend built-in default
                path = weights or BACKEND_WEIGHTS.get(name) or b.default_weights
                log.info(f"loading {name} ({path}) ...")
                b.load(path, **self._load_opts, **self._backend_options(name))
                new.append(b)
        except Exception as e:  # keep the old model on any failure
            for b in new:
                b.unload()
            old = self._active_spec
            log.error(f"failed to load {mode!r}: {e}. "
                      + (f"Keeping {old[0]!r}." if old else "No detector is running."))
            self._loading_spec = None
            if old is not None:
                # the parameters already hold the failed request: put the running
                # ones back (in one step, so the callback sees the complete spec)
                self.set_parameters_atomically(self._spec_to_params(old))
            return

        with self._lock:
            old_backends, self._active = self._active, new
            self._active_spec = spec
        self._loading_spec = None
        for b in old_backends:   # no inference can be using them any more
            b.unload()
        log.info(f"active: {mode!r} -> {[f'{b.name}:{b.weights}' for b in new]}")

    # --------------------------------------------------------------- runtime

    def _image_cb(self, msg: Image) -> None:
        arrival = self.get_clock().now().to_msg()  # before conversion / inference
        if not self._active:
            return
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"cv_bridge: {e}", throttle_duration_sec=5)
            return
        stamp = msg.header.stamp
        if not self.use_image_stamp or (stamp.sec == 0 and stamp.nanosec == 0):
            stamp = arrival

        results = []
        with self._lock:
            conf = self.conf_threshold
            for b in self._active:
                try:
                    results.append((b, b.infer(bgr, conf)))
                except Exception as e:
                    self.get_logger().error(f"{b.name} inference failed: {e}", throttle_duration_sec=5)

        all_dets = []
        for b, dets in results:
            # ids keep counting over the backends: unique within the frame
            self.detect_pub.publish(to_detection2d_array(dets, make_header(stamp, b.name), len(all_dets) + 1))
            all_dets.extend(dets)
        if not results:
            return
        tag = "+".join(b.name for b, _ in results)
        header = make_header(stamp, tag)
        if self.mask_pub.get_subscription_count() > 0:
            self.mask_pub.publish(self._bridge.cv2_to_imgmsg(instance_mask(all_dets, bgr.shape), "mono8", header))
        if self.publish_visualization and self.vis_pub.get_subscription_count() > 0:
            names = {}
            for b, _ in results:
                names.update(b.class_names)
            vis = draw_visualization(bgr, all_dets, names)
            self.vis_pub.publish(self._bridge.cv2_to_imgmsg(vis, "bgr8", header))

    def shutdown(self) -> None:
        self.destroy_subscription(self._sub)
        self.wait_until_idle(10.0)
        with self._lock:
            old, self._active = self._active, []
        for b in old:
            b.unload()


# Detection list -> ROS messages and visualization image

def to_detection2d_array(dets: Sequence[Detection], header: Header, first_id: int = 1) -> Detection2DArray:
    """One Detection2D per object: bbox center/size in original pixels, one
    hypothesis (class id, score) and id = first_id, first_id + 1, ...: the
    object's pixel value in the mask image, see instance_mask()."""
    msg = Detection2DArray()
    msg.header = header
    for i, d in enumerate(dets):
        det = Detection2D()
        det.header = header
        det.id = str(first_id + i)
        cx, cy = d.center
        w, h = d.size
        det.bbox.center.position.x = float(cx)
        det.bbox.center.position.y = float(cy)
        det.bbox.size_x = float(w)
        det.bbox.size_y = float(h)
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = str(int(d.class_id))
        hyp.hypothesis.score = float(d.score)
        det.results.append(hyp)
        msg.detections.append(det)
    return msg


def instance_mask(dets: Sequence[Detection], shape_hw, first_id: int = 1) -> np.ndarray:
    """All masks of a frame in one uint8 image: pixel = id of the object
    (first_id + index in dets, as in to_detection2d_array), 0 = background.
    Where masks overlap the smaller object is kept; ids above 255 are not drawn."""
    out = np.zeros(tuple(shape_hw[:2]), dtype=np.uint8)
    masks = [(np.count_nonzero(d.mask), first_id + i, d.mask) for i, d in enumerate(dets)
             if d.mask is not None and first_id + i <= 255]
    for _, obj_id, mask in sorted(masks, key=lambda m: -m[0]):
        out[mask.astype(bool, copy=False)] = obj_id
    return out


def _color_for(class_id: int):
    # deterministic per class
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
    """frame_id convention kept from the ROS 1 code: '<backend>_detections'."""
    h = Header()
    h.stamp = stamp
    h.frame_id = f"{backend_name.replace('-', '_')}_detections"
    return h
