#!/usr/bin/env python3

import rospy
import cv2
import torch
import numpy as np
import time
import PIL.Image
import matplotlib.pyplot as plt
import os

# ROS imports
from sensor_msgs.msg import Image
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge, CvBridgeError
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from std_msgs.msg import Header

# (09/01) SAM2/yolov7 imports are LAZY (inside their loaders): the yolov8
# backend needs neither package, and the top-level imports made the whole
# node unimportable in environments without sam2 installed.


class YOLOv7SAM2ImmediateDetector:
    def __init__(self, detection_model="yolov7-sam2", dual_fisheye=None, fisheye_width=None):
        rospy.loginfo("Initializing YOLOv7+SAM2 Immediate Detector (No Synchronization)...")

        # "yolov7-sam2": sole detector on /yolo/detection
        # "v7+v8": runs alongside YOLOv8, sharing /yolo/detection (results are
        # distinguished downstream by header.frame_id)
        self.detection_model = detection_model
        rospy.loginfo(f"YOLOv7+SAM2 detector mode: {self.detection_model}")

        self.w_org = 1280
        self.h_org = 720
        self.bridge = CvBridge()
        self.id = 0
        self.img_data = None
        
        # Setup device
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self._setup_cuda_optimizations()
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            rospy.logwarn("MPS device support is preliminary")
        else:
            self.device = torch.device("cpu")
            rospy.logwarn("Using CPU device - performance may be limited")
        
        rospy.loginfo(f"YOLOv7+SAM2 using device: {self.device}")
        
        # (09/01) detector backend switch: "yolov7_sam2" = legacy two-model
        # chain; "yolov8" = single ultralytics seg model (box+mask in one pass,
        # no SAM2 -> much cheaper). Same output topics/format either way.
        # private first, then GLOBAL fallback: the detector is constructed
        # inside spot_base (possibly a child process with its own node name),
        # so ~params passed on the spot_base command line may not resolve here.
        # "rosparam set /detector_backend yolov8" always works.
        self.backend = rospy.get_param("~detector_backend", rospy.get_param("/detector_backend", "yolov7_sam2"))
        self.v8_conf = float(rospy.get_param("~v8_conf", rospy.get_param("/v8_conf", 0.4)))
        rospy.loginfo("detector_backend resolved to: %s" % self.backend)
        if self.backend == "yolov8":
            from ultralytics import YOLO
            # global fallback, same pattern as detector_backend: the node is
            # anonymous so its private params cannot be preset by name
            w = rospy.get_param("~yolov8_weights", rospy.get_param("/yolov8_weights", "/root/spot_ws/src/spot/scripts/yolov8m-seg.pt"))
            self.v8_model = YOLO(w)
            rospy.loginfo("detector_backend=yolov8: %s (conf %.2f); yolov7/SAM2 NOT loaded" % (w, self.v8_conf))
        else:
            # Load models
            self._load_yolov7_model()
            self._load_sam2_model()
        
        # ROS subscribers and publishers
        # self.img_sub = rospy.Subscriber('/spot_image', Image, self.image_callback, queue_size=1)

        # (08/26) dual raw-fisheye mode: detect on /camera_front + /camera_back and publish
        # detections in a COMBINED side-by-side image (front u in [0,Wf), back u in [Wf,2Wf)),
        # matching map_manager color_sensor_type: omnidir_dual. Default off = legacy /rgb_spot pano.
        # explicit kwargs (e.g. from spot_base) win; else fall back to this node's private params
        self.dual_fisheye = (rospy.get_param("~dual_fisheye", False) if dual_fisheye is None else bool(dual_fisheye))
        self.fisheye_width = int(rospy.get_param("~fisheye_width", 1440) if fisheye_width is None else fisheye_width)   # Wf per camera
        # stamp mode for the published Detection2DArray. "now" = ROS1 rospy.Time.now() (arrival);
        # "image" = the source image's own header.stamp. Default DEPENDS ON MODE:
        #   dual_fisheye (insta360): "now" — the insta360 driver stamps on the camera/SDK clock
        #     (~60 s ahead of rostime), which breaks downstream sync, so we must re-stamp.
        #   single-image (SPOT-CAM /spot_image): "image" — its header.stamp is already correct ROS
        #     time (true capture instant), so keep it (this is the original behaviour; using "now"
        #     here adds the SPOT-CAM+bridge latency and changes the downstream timing).
        # Override explicitly with ~detection_stamp if needed.
        _default_stamp = "now" if self.dual_fisheye else "image"
        self.detection_stamp = rospy.get_param("~detection_stamp", _default_stamp)
        self._arrival_stamp = None   # set at each callback start (image arrival, before inference)
        if self.dual_fisheye:
            # synchronize front+back so ONE combined message is published per pair (matches the
            # map's single combined image; no front/back competition on the shared topics).
            import message_filters
            # queue_size=1 on each subscriber DROPS backlog at the transport layer (keep only the
            # latest frame while the ~3 Hz SAM inference is busy); sync queue 2 is just enough to
            # pair front+back (same SDK frame -> near-identical stamps). This makes the detection
            # stamp track true arrival (no variable inference backlog) so insta360_image_delay can be
            # the stable driver+bridge latency (~0.4 s) instead of ~0.9 s. buff_size > frame size
            # avoids TCP re-buffering latency on the ~230 KB compressed images.
            sub_f = message_filters.Subscriber('/camera_front/compressed', CompressedImage, queue_size=1, buff_size=2**22)
            sub_b = message_filters.Subscriber('/camera_back/compressed',  CompressedImage, queue_size=1, buff_size=2**22)
            self.dual_sync = message_filters.ApproximateTimeSynchronizer([sub_f, sub_b], queue_size=2, slop=0.10)
            self.dual_sync.registerCallback(self.dual_callback)
            self._dual_subs = (sub_f, sub_b)
            rospy.loginfo("YOLOv7+SAM2 DUAL-FISHEYE (synced): /camera_front/compressed + /camera_back/compressed, Wf=%d -> combined %d; ONE combined detection/vis/mask per pair" % (self.fisheye_width, 2*self.fisheye_width))
        else:
            # non-dual: subscribe a single raw Image topic. Default /rgb_spot (pano); set
            # ~image_topic:=/spot_image to use the Spot-CAM image (line 67 legacy way).
            image_topic = rospy.get_param("~image_topic", "/spot_image")
            self.img_sub = rospy.Subscriber(image_topic, Image, self.image_callback, queue_size=1)
            rospy.loginfo("YOLOv7+SAM2 single-image mode: subscribing %s" % image_topic)


        # Publishers - IMMEDIATE publication, no synchronization
        self.yolo_detect_pub = rospy.Publisher('/yolov7_sam2/detection', Detection2DArray, queue_size=10)
        self.yolo_vis_pub = rospy.Publisher('/yolov7_sam2/visualization', Image, queue_size=10)
        self.yolo_mask_pub = rospy.Publisher('/yolov7_sam2/mask', Image, queue_size=10)
        
        rospy.loginfo("YOLOv7+SAM2 Immediate Detector initialized successfully!")
        rospy.loginfo("Publishing detections IMMEDIATELY - no synchronization delays!")

    def _setup_cuda_optimizations(self):
        """Setup CUDA optimizations"""
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def _load_yolov7_model(self):
        import yolov7
        if not hasattr(yolov7, "load"):
            raise ImportError(
                f"'import yolov7' resolved to {yolov7.__file__} instead of the pip "
                "yolov7detect package - remove the shadowing file from sys.path")
        globals()["yolov7"] = yolov7
        """Load YOLOv7 model exactly like the working yolo_sam2.py"""
        try:
            self.model_path = "/root/spot_ws/src/spot/models/best.7.10.pt"
            
            rospy.loginfo(f"Loading YOLOv7 model from: {self.model_path}")
            
            # Use exactly the same method as your working yolo_sam2.py
            if torch.cuda.is_available():
                self.model = yolov7.load(self.model_path).to(self.device)
            elif torch.backends.mps.is_available():
                self.model = yolov7.load(self.model_path)
            else:
                self.model = yolov7.load(self.model_path)
            
            # rospy.loginfo(f"✓ YOLOv7 model successfully loaded")
                
        except Exception as e:
            rospy.logerr(f"Failed to load YOLOv7 model: {e}")
            raise

    def _load_sam2_model(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        globals()["build_sam2"] = build_sam2
        globals()["SAM2ImagePredictor"] = SAM2ImagePredictor
        """Load SAM2 model"""
        try:
            root_path = os.path.dirname(sam2.__file__)
            root_path = os.path.dirname(root_path)
            sam2_checkpoint = f"{root_path}/checkpoints/sam2.1_hiera_tiny.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
            
            sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=self.device)
            self.sam2_predictor = SAM2ImagePredictor(sam2_model)
            # rospy.loginfo("SAM2 model loaded successfully")
        except Exception as e:
            rospy.logerr(f"Failed to load SAM2 model: {e}")
            raise

    def show_mask(self, mask, img, random_color=True):
        """Apply mask overlay to image"""
        if mask is None or img is None:
            rospy.logwarn("Mask or image is None!")
            return img
        
        # Ensure mask is 8-bit binary
        mask = mask.astype(np.uint8) * 255
        mask_image = np.zeros((*mask.shape, 3), dtype=np.uint8)
        
        # Generate color
        color = np.random.rand(3) if random_color else np.array([1, 0, 0])  # Default red
        mask_image[mask > 0] = (color * 255).astype(np.uint8)
        
        # Resize mask_image if dimensions don't match
        if mask_image.shape[:2] != img.shape[:2]:
            mask_image = cv2.resize(mask_image, (img.shape[1], img.shape[0]))
        
        # Ensure both images are 3-channel
        if len(img.shape) == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        if mask_image.shape[2] == 1:
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_GRAY2BGR)
        
        # Blend mask with image
        alpha = 0.6
        overlay = cv2.addWeighted(img, 1, mask_image, alpha, 0)
        return overlay

    def _detect_on_image(self, cv_img, u_off):
        if getattr(self, "backend", "yolov7_sam2") == "yolov8":
            return self._detect_on_image_v8(cv_img, u_off)
        return self._detect_on_image_v7(cv_img, u_off)

    def _detect_on_image_v8(self, cv_img, u_off):
        """(09/01) single-model backend: ultralytics YOLOv8-seg gives boxes AND
        instance masks in one pass. Emits the exact same Detection2D format as
        the v7+SAM2 path (combined-canvas mono8 source_img masks)."""
        import numpy as np
        img_overlay = np.array(cv_img, copy=True)
        mask_base = np.zeros(img_overlay.shape[:2], dtype=np.uint8)
        detections = []
        r = self.v8_model(cv_img, conf=self.v8_conf, verbose=False)[0]
        names = r.names
        if r.boxes is None or len(r.boxes) == 0:
            return detections, img_overlay, (mask_base * 255).astype(np.uint8)
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cats  = r.boxes.cls.cpu().numpy()
        masks_np = None
        if r.masks is not None:
            m = r.masks.data.cpu().numpy()  # (N, h, w) model-scale
            H, W = img_overlay.shape[:2]
            masks_np = np.zeros((m.shape[0], H, W), dtype=np.uint8)
            for i in range(m.shape[0]):
                masks_np[i] = (cv2.resize(m[i], (W, H), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                mask_base = np.where(mask_base + masks_np[i] > 0, 1, 0)
                img_overlay = self.show_mask(masks_np[i], img_overlay)
        self._draw_bounding_boxes(img_overlay, boxes.astype(int), confs, cats, names)
        for i, (bbox, conf_score, cat_id) in enumerate(zip(boxes, confs, cats)):
            detection = Detection2D()
            detection.bbox.center.x = float((bbox[0] + bbox[2]) / 2) + u_off
            detection.bbox.center.y = float((bbox[1] + bbox[3]) / 2)
            detection.bbox.size_x = float(abs(bbox[2] - bbox[0]))
            detection.bbox.size_y = float(abs(bbox[3] - bbox[1]))
            hypothesis = ObjectHypothesisWithPose(); hypothesis.id = int(cat_id); hypothesis.score = float(conf_score)
            detection.results.append(hypothesis)
            if masks_np is not None and i < masks_np.shape[0]:
                try:
                    mask_img = masks_np[i] * 255
                    if self.dual_fisheye:
                        Wf = self.fisheye_width; Hf = mask_img.shape[0]
                        combined = np.zeros((Hf, 2 * Wf), dtype=np.uint8)
                        w = min(mask_img.shape[1], Wf)
                        combined[:, u_off:u_off + w] = mask_img[:, :w]
                        detection.source_img = self.bridge.cv2_to_imgmsg(combined, encoding="mono8")
                    else:
                        detection.source_img = self.bridge.cv2_to_imgmsg(mask_img, encoding="mono8")
                except Exception as e:
                    rospy.logwarn("v8 mask attach failed: %s" % e)
            detections.append(detection)
        return detections, img_overlay, (mask_base * 255).astype(np.uint8)

    def _detect_on_image_v7(self, cv_img, u_off):
        """Run YOLOv7 + SAM2 on ONE camera image. Returns (detections, vis_bgr, mask_bin_u8).
        detections: Detection2D list with bbox.center.x += u_off and source_img a 2*Wf-wide combined
        canvas (dual) / per-image mask (single). vis_bgr and mask are the per-camera (Wf-wide) outputs."""
        results = self.model(cv_img)
        names = self.model.names
        p = results.pred[0]
        img_overlay = np.array(cv_img, copy=True)
        mask_base = np.zeros(img_overlay.shape[:2], dtype=np.uint8)
        detections = []
        if len(p) == 0:
            return detections, img_overlay, (mask_base * 255).astype(np.uint8)
        box, conf, cat = p[:, :4], p[:, 4], p[:, 5]
        input_boxes = box.int()
        image_rgb = cv2.cvtColor(img_overlay, cv2.COLOR_BGR2RGB)
        self.sam2_predictor.set_image(image_rgb)
        masks = None
        if input_boxes.size(0) > 0:
            masks, scores, _ = self.sam2_predictor.predict(point_coords=None, point_labels=None, box=input_boxes, multimask_output=False)
            for mask in masks:
                mask = mask.squeeze(0) if mask.shape[0] == 1 else mask
                mask_base = np.where(mask_base + mask > 0, 1, 0)
                img_overlay = self.show_mask(mask, img_overlay)
        self._draw_bounding_boxes(img_overlay, input_boxes, conf, cat, names)
        for i, (bbox, conf_score, cat_id) in enumerate(zip(box, conf, cat)):
            detection = Detection2D()
            detection.bbox.center.x = float((bbox[0] + bbox[2]) / 2) + u_off
            detection.bbox.center.y = float((bbox[1] + bbox[3]) / 2)
            detection.bbox.size_x = float(abs(bbox[2] - bbox[0]))
            detection.bbox.size_y = float(abs(bbox[3] - bbox[1]))
            hypothesis = ObjectHypothesisWithPose(); hypothesis.id = int(cat_id); hypothesis.score = float(conf_score)
            detection.results.append(hypothesis)
            if masks is not None and i < len(masks):
                try:
                    mask = masks[i]
                    if mask.ndim == 3:
                        mask_img = mask[0] if mask.shape[0] == 1 else (mask[:, :, 0] if mask.shape[2] == 1 else mask)
                    elif mask.ndim == 2:
                        mask_img = mask
                    else:
                        continue
                    mask_img = (mask_img > 0.5).astype(np.uint8) * 255
                    if self.dual_fisheye:
                        Wf = self.fisheye_width; Hf = mask_img.shape[0]
                        combined = np.zeros((Hf, 2 * Wf), dtype=np.uint8)
                        w = min(mask_img.shape[1], Wf)
                        combined[:, u_off:u_off + w] = mask_img[:, :w]
                        detection.source_img = self.bridge.cv2_to_imgmsg(combined, encoding="mono8")
                    else:
                        detection.source_img = self.bridge.cv2_to_imgmsg(mask_img, encoding="mono8")
                except Exception as e:
                    rospy.logwarn("mask attach failed: %s" % e)
            detections.append(detection)
        return detections, img_overlay, (mask_base * 255).astype(np.uint8)

    def dual_callback(self, front_msg, back_msg):
        """Synchronized front+back -> ONE combined Detection2DArray (front + back detections, masks
        in one 2*Wf canvas) + ONE combined vis (front|back) + ONE combined mask. Matches map_manager's
        single combined image and removes the front/back topic competition."""
        self._arrival_stamp = rospy.Time.now()   # pair arrival (before inference)
        try:
            front = self.bridge.compressed_imgmsg_to_cv2(front_msg, "bgr8")
            back  = self.bridge.compressed_imgmsg_to_cv2(back_msg, "bgr8")
        except Exception as e:
            rospy.logerr("dual decode failed: %s" % e); return
        det_f, vis_f, mask_f = self._detect_on_image(front, 0)
        det_b, vis_b, mask_b = self._detect_on_image(back, self.fisheye_width)
        arr = Detection2DArray()
        arr.header.stamp = self._arrival_stamp if self.detection_stamp == "now" else front_msg.header.stamp
        arr.header.frame_id = "yolov7_sam2_detections"
        arr.detections = det_f + det_b
        self.yolo_detect_pub.publish(arr)
        Wf = self.fisheye_width
        def fit(a, ch):
            if a.shape[1] == Wf: return a
            out = np.zeros((a.shape[0], Wf, ch) if ch else (a.shape[0], Wf), dtype=a.dtype)
            w = min(a.shape[1], Wf)
            out[:, :w] = a[:, :w]
            return out
        try:
            self.yolo_vis_pub.publish(self.bridge.cv2_to_imgmsg(np.hstack([fit(vis_f, 3), fit(vis_b, 3)]), encoding="bgr8"))
            self.yolo_mask_pub.publish(self.bridge.cv2_to_imgmsg(np.hstack([fit(mask_f, 0), fit(mask_b, 0)]), encoding="mono8"))
        except Exception as e:
            rospy.logwarn("combined vis publish failed: %s" % e)
        rospy.loginfo_throttle(2.0, "dual detect: front %d + back %d dets (combined 2x%d)" % (len(det_f), len(det_b), Wf))

    def image_callback(self, data, cam='front'):
        """Main callback for processing incoming images. cam in {'front','back'} tags the
        source fisheye in dual mode (used to place detections in the combined image)."""
        # print("enter image callback")
        try:
            self._arrival_stamp = rospy.Time.now()   # image arrival (before inference)
            # Store latest image for visualization
            self.latest_image = data
            
            # Convert ROS image to OpenCV format (CompressedImage from the bridged
            # /camera_*/compressed topics, or a raw Image from /rgb_spot / /spot_image)
            if isinstance(data, CompressedImage):
                cv_img = self.bridge.compressed_imgmsg_to_cv2(data, "bgr8")
            else:
                cv_img = self.bridge.imgmsg_to_cv2(data, "bgr8")
            self.img_data = cv_img.copy()
            
            # Perform YOLOv7 detection
            start_time = time.time()
            results = self.model(cv_img)
            names = self.model.names
            yolo_time = time.time() - start_time
            
            # rospy.logdebug(f"YOLO execution time: {yolo_time:.6f} seconds")
            # rospy.loginfo(f"YOLO execution time: {yolo_time:.6f} seconds for {cam}")
            
            # Process and publish results
            self._publish_detection_results(results, names, data, cam)
            
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge error: {e}")
        except Exception as e:
            rospy.logerr(f"Error in image callback: {e}")

    def _draw_bounding_boxes(self, img, boxes, confs, cats, names):
        """Draw bounding boxes and labels on image"""
        tl = 1  # line thickness
        
        for (x1, y1, x2, y2), conf_score, category in zip(boxes, confs, cats):
            label = f"{names[int(category)]} {conf_score * 100:.1f}%"
            color = (0, 0, 255)  # Red
            
            c1, c2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, c1, c2, color, tl, lineType=cv2.LINE_AA)
            
            # Add label
            tf = max(tl - 1, 1)
            t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
            c2_label = (c1[0] + t_size[0], c1[1] - t_size[1] - 3)
            cv2.rectangle(img, c1, c2_label, color, -1, cv2.LINE_AA)
            cv2.putText(img, label, (c1[0], c1[1] - 2), 0, tl / 3, (225, 255, 255), thickness=tf, lineType=cv2.LINE_AA)

    def _publish_detection_results(self, results, names, ros_image_msg, cam='front'):
        """Process YOLOv7 and SAM2 detections and publish results immediately.
        In dual_fisheye mode, back-camera detections are shifted into the right half of the
        combined image (bbox.center.x += Wf) and each mask is placed into a 2*Wf-wide canvas."""
        start_time = time.time()
        self.id += 1
        u_off = self.fisheye_width if (self.dual_fisheye and cam == 'back') else 0
        
        # Extract detections from YOLOv7 results
        p = results.pred[0]
        if len(p) == 0:
            rospy.logdebug("No detections found")
            self._publish_empty_results(ros_image_msg)
            return
        
        box, conf, cat = p[:, :4], p[:, 4], p[:, 5]
        input_boxes = box.int()
        
        # Prepare image for SAM2
        img_overlay = np.array(self.img_data, copy=True)
        image_rgb = cv2.cvtColor(img_overlay, cv2.COLOR_BGR2RGB)
        
        # SAM2 segmentation
        sam_start = time.time()
        self.sam2_predictor.set_image(image_rgb)
        
        masks = None
        mask_base = np.zeros(img_overlay.shape[:2], dtype=np.uint8)
        
        if input_boxes.size(0) > 0:
            masks, scores, _ = self.sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False,
            )
            
            # Apply masks to create overlay and combined mask
            for mask in masks:
                mask = mask.squeeze(0) if mask.shape[0] == 1 else mask
                mask_base = np.where(mask_base + mask > 0, 1, 0)
                img_overlay = self.show_mask(mask, img_overlay)
        
        sam_time = time.time() - sam_start
        
        # Draw bounding boxes and labels
        self._draw_bounding_boxes(img_overlay, input_boxes, conf, cat, names)
        
        try:
            # Convert images to ROS messages
            vis_msg = self.bridge.cv2_to_imgmsg(img_overlay, encoding="bgr8")
            mask_base_8bit = (mask_base * 255).astype(np.uint8)
            mask_msg = self.bridge.cv2_to_imgmsg(mask_base_8bit, encoding="mono8")
            
            # Create Detection2DArray for shared /yolo/detection topic
            detection_array = Detection2DArray()
            detection_array.header.stamp = self._arrival_stamp if self.detection_stamp == "now" else ros_image_msg.header.stamp
            detection_array.header.frame_id = "yolov7_sam2_detections"  # Distinguish YOLOv7+SAM2 results
            
            for i, (bbox, conf_score, cat_id) in enumerate(zip(box, conf, cat)):
                # Create Detection2D
                detection = Detection2D()
                detection.bbox.center.x = float((bbox[0] + bbox[2]) / 2) + u_off
                detection.bbox.center.y = float((bbox[1] + bbox[3]) / 2)
                detection.bbox.size_x = float(abs(bbox[2] - bbox[0]))
                detection.bbox.size_y = float(abs(bbox[3] - bbox[1]))
                
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.id = int(cat_id)
                hypothesis.score = float(conf_score)
                detection.results.append(hypothesis)
                
                # Add individual mask if available
                if masks is not None and i < len(masks):
                    try:
                        mask = masks[i]
                        
                        # Handle different mask shapes properly
                        if mask.ndim == 3:
                            if mask.shape[0] == 1:
                                mask_img = mask[0]
                            elif mask.shape[2] == 1:
                                mask_img = mask[:, :, 0]
                            else:
                                mask_img = mask
                        elif mask.ndim == 2:
                            mask_img = mask
                        else:
                            rospy.logwarn(f"Unexpected mask dimensions: {mask.shape}")
                            continue
                        
                        # Ensure mask is binary and convert to uint8
                        mask_img = (mask_img > 0.5).astype(np.uint8) * 255
                        if self.dual_fisheye:
                            # place this camera's mask into a combined 2*Wf-wide canvas so
                            # map_manager (imgCols_ == 2*Wf) indexes it in combined coords
                            Wf = self.fisheye_width
                            Hf = mask_img.shape[0]
                            combined = np.zeros((Hf, 2 * Wf), dtype=np.uint8)
                            w = min(mask_img.shape[1], Wf)
                            combined[:, u_off:u_off + w] = mask_img[:, :w]
                            mask_ros_msg = self.bridge.cv2_to_imgmsg(combined, encoding="mono8")
                        else:
                            mask_ros_msg = self.bridge.cv2_to_imgmsg(mask_img, encoding="mono8")
                        detection.source_img = mask_ros_msg
                        
                    except Exception as e:
                        rospy.logwarn(f"Failed to attach mask to detection {i}: {e}")
                
                detection_array.detections.append(detection)
            
            # Publish all messages immediately
            self.yolo_vis_pub.publish(vis_msg)
            self.yolo_mask_pub.publish(mask_msg)
            self.yolo_detect_pub.publish(detection_array)  # Shared topic with YOLOv8
            
            total_time = time.time() - start_time
            # rospy.loginfo(f"Published YOLOv7+SAM2 detection #{self.id} with {len(detection_array.detections)} detections")
            # rospy.logdebug(f"Total processing time: {total_time:.6f} seconds (SAM2: {sam_time:.6f}s)")
            
            return detection_array
            
        except Exception as e:
            rospy.logerr(f"Failed to publish results: {e}")
            return None

    def _publish_empty_results(self, ros_image_msg):
        """Publish empty results when no detections are found"""
        try:
            # Create empty detection array
            detection_array = Detection2DArray()
            detection_array.header.stamp = self._arrival_stamp if self.detection_stamp == "now" else ros_image_msg.header.stamp
            detection_array.header.frame_id = "yolov7_sam2_detections"
            
            # Publish empty results to shared topic
            self.yolo_detect_pub.publish(detection_array)
            
        except Exception as e:
            rospy.logerr(f"Failed to publish empty results: {e}")


def main():
    rospy.init_node('yolov7_sam2_immediate_detector', anonymous=True)
    
    try:
        detector = YOLOv7SAM2ImmediateDetector()
        rospy.loginfo("YOLOv7+SAM2 Immediate Detector started successfully!")
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("YOLOv7+SAM2 Immediate Detector interrupted")
    except Exception as e:
        rospy.logerr(f"Failed to start YOLOv7+SAM2 Immediate Detector: {e}")
    finally:
        rospy.loginfo("YOLOv7+SAM2 Immediate Detector shutting down")


if __name__ == '__main__':
    main()
