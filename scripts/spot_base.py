#!/usr/bin/env python3
import rospy
import rospkg
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge, CvBridgeError
from spot.msg import SemanticLabel
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String
import spot.spot_spot as spot
import spot.spot_move as spot_move
import spot.spot_webrtc as spot_webrtc

import cv2
import time
import math
import threading
import traceback
import time
import bosdyn.client
import bosdyn.client.lease
import bosdyn.client.util
import bosdyn.geometry
import multiprocessing as mp
import bosdyn.client.math_helpers as math_helpers
from nav_msgs.msg import Path
from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger, TriggerResponse
from bosdyn.client.graph_nav import GraphNavClient
from bosdyn.client.math_helpers import Quat, SE3Pose
from bosdyn.client.frame_helpers import get_vision_tform_body
from bosdyn.client.robot_state import RobotStateClient
from bosdyn.client.frame_helpers import ODOM_FRAME_NAME, VISION_FRAME_NAME, BODY_FRAME_NAME, get_se2_a_tform_b
from bosdyn.client.robot_command import RobotCommandBuilder, RobotCommandClient, blocking_stand, blocking_sit, blocking_selfright
from bosdyn.api.basic_command_pb2 import RobotCommandFeedbackStatus
from bosdyn.api.geometry_pb2 import SE2Velocity, SE2VelocityLimit, Vec2
from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2
from scipy.spatial.transform import Rotation as R
import numpy as np
import torch
import os
import random
import threading
# yolo v8
import PIL.Image
import cv2
import PIL
import torch 
import numpy as np

from ultralytics import YOLO
import rospy

from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from vision_msgs.msg import Detection2DArray, Detection2D, BoundingBox2D, ObjectHypothesisWithPose
import tf2_ros

# Import the YOLOv7+SAM2 immediate detector by absolute path so the catkin
# devel-space wrapper scripts can never shadow it
import os
import importlib.util
spec = importlib.util.spec_from_file_location("yolov7_sam2_node", os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov7_sam2_node.py"))
yolov7_sam2_node = importlib.util.module_from_spec(spec)
spec.loader.exec_module(yolov7_sam2_node)
YOLOv7 = yolov7_sam2_node.YOLOv7SAM2ImmediateDetector

class yolo_seg:
    def __init__(self):
        # self.w_org = 1280
        # self.h_org = 720
        self.w_org = None
        self.h_org = None
        ## new - add the GPU as the device
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"Yolo device: {self.device}")
        self.model = YOLO("/root/spot_ws/src/spot/models/yolov8m-seg.pt")
        self.model.to(self.device)
        print(f"model is on device: {self.model.device}")
        self.last_time = None
        ## new
        self.img_resized = None
        self.bridge = CvBridge()
        self.img_sub = rospy.Subscriber('/spot_image', Image, self.image_callback)
        # self.img_sub = rospy.Subscriber('/rgb_spot', Image, self.image_callback)            # 0825 insta360 psudeo
        self.yolo_vis_pub = rospy.Publisher('/yolo/visualization', Image, queue_size=10)
        self.yolo_mask_pub = rospy.Publisher('/yolo/mask', Image, queue_size=10)
        self.yolo_detect_pub = rospy.Publisher('/yolo/detection', Detection2DArray, queue_size=10)        
        self.img_data = None
        # self.obj_label_of_interest = [56, 57, 60, 62]

    def plot(self, results):
        for i, r in enumerate(results):
            # Plot results image
            im_bgr = r.plot()  # BGR-order numpy array
            im_rgb = PIL.Image.fromarray(im_bgr[..., ::-1])  # RGB-order PIL image  

            # Show results to screen (in supported environments)
            r.show()

# For check repeated path_msg

            # Save results to disk
            r.save(filename=f"results{i}.jpg")

    def publish_results(self, results):
        if (self.w_org is None) or (self.h_org is None):
            # If the original image size is not set, skip publishing
            rospy.logwarn("Original image size not set, skipping YOLOv8 results publishing.")
            return
        # Use real-time timestamp to avoid collisions with YOLOv7+SAM2
        inference_completion_time = rospy.Time.now()
        detection_array = Detection2DArray()
        detection_array.header.stamp = inference_completion_time
        # Set frame_id based on detection mode for collision avoidance
        detection_array.header.frame_id = "yolov8_detections"
        
        for i, r in enumerate(results): # i always 0
            # publish visualizaiton image
            im_bgr = r.plot()  # BGR-order numpy array
            ros_img = self.bridge.cv2_to_imgmsg(im_bgr, encoding="bgr8")
            self.yolo_vis_pub.publish(ros_img)
            # publish detection results
            if r.boxes.cls.shape[0] == 0:
                # Publish empty detection array with YOLOv8 frame_id
                self.yolo_detect_pub.publish(detection_array)
                return
            
            # make an empty mask
            mask_base = np.zeros((self.h_org, self.w_org), dtype=np.uint8)
            for j in range(r.boxes.cls.shape[0]): # number of bounding boxes in current frame
                # if int(r.boxes.cls[j]) not in self.obj_label_of_interest:
                #     continue
                detection = Detection2D()
                result = ObjectHypothesisWithPose()
                result.id = int(r.boxes.cls[j])
                result.score = float(r.boxes.conf[j])
                detection.results.append(result)
                detection.bbox.center.x = r.boxes.xywh[j][0]
                detection.bbox.center.y = r.boxes.xywh[j][1]
                detection.bbox.size_x = r.boxes.xywh[j][2]
                detection.bbox.size_y = r.boxes.xywh[j][3]
                mask = r.masks.data[j,:,:]
                mask = mask.cpu().numpy().astype(np.uint8)
                # any pixel is not 0 in either mask_base or mask, set it to 1. else set it to 0
                mask = cv2.resize(mask, (self.w_org, self.h_org))
                # if result.id == 56:
                mask_base = np.where(mask_base + mask > 0, 1, 0)
                mask = mask * 255
                # import pdb; pdb.set_trace()
                mask = PIL.Image.fromarray(mask)
                mask = self.bridge.cv2_to_imgmsg(np.array(mask), encoding="mono8")
                detection.source_img = mask
                detection_array.detections.append(detection)
            
            mask_base = (mask_base * 255).astype(np.uint8)
            mask_base = PIL.Image.fromarray(mask_base)
            mask_base_msg = self.bridge.cv2_to_imgmsg(np.array(mask_base), encoding="mono8")
            self.yolo_mask_pub.publish(mask_base_msg)
            
            # Publish to shared /yolo/detection topic
            self.yolo_detect_pub.publish(detection_array)
        
 

    def image_callback(self, data):
        print("enter image callback")
        try:
            cv_img = self.bridge.imgmsg_to_cv2(data, "bgr8")

            self.img_data = data
        except CvBridgeError as e:
            print(e)
        self.h_org = cv_img.shape[0]
        self.w_org = cv_img.shape[1]
        start_time = time.time()
        results = self.model.predict(source=cv_img, save=False, save_txt=False, stream=True, verbose=False)
        # self.plot(results)
        print("sub img")
        self.publish_results(results)

    # make bounding box and semantic mask msg from yolo results->Detection2DArray
    def make_msg(self, results):
        print("make_msg")
        detection_array = Detection2DArray()
        for i, r in enumerate(results):
            print("get r")
            detection = Detection2D()
            detection.header.stamp = self.img_data.header.stamp
            detection.header.frame_id = "yolo_result"
            for j in range(r.boxes.cls.shape[0]): # number of bounding boxes in current frame
                box = BoundingBox2D()
                box.results[0].id = r.boxes.cls[j]
                box.results[0].score = r.boxes.conf[j]
                box.center.x = r.boxes.xywh[j][0]
                box.center.y = r.boxes.xywh[j][1]
                box.size_x = r.boxes.xywh[j][2]
                box.size_y = r.boxes.xywh[j][3]
                detection.results.append(box)
            detection_array.detections.append(detection)
        return detection_array



robot = None
robot_state_client = None
robot_command_client = None

# For check repeated path_msg
hist_path = None

p = None
webrtc_thread = None
shutdown_flag = None
reached_goal = None
goal_mode = ["subscribe", "click"]

class spotMoveBase:
    def __init__(self):
        
        # params:
        self.reach_tolerance = 0.15

        self.cmd_id = None
        self.rotate_cmd_id = None
        self.rotate_flag = False # rotation needed = True
        self.img = None
        self.img_received = False
        self.heading = None
        self.v_lin = 0.35
        self.v_ang = 0.5
        self.mobility_params = self.set_mobility_params(self.v_lin, self.v_lin, self.v_ang, -self.v_lin, -self.v_lin, -self.v_ang)
        self.position = None
        self.thresh_rotate_angle_diff = 0.03
        # (09/07) wall-clock deadline of the in-flight rotation command: the
        # status timer gives up on a rotation that never reports AT_GOAL /
        # TIMED_OUT and sends the move command instead
        self.rotate_deadline = None

        # goal mode flag
        self.goal_mode = "subscribe"

        # detection model: "yolov8" (YOLOv8-seg only), "yolov7-sam2"
        # (YOLOv7+SAM2 only), or "v7+v8" (both simultaneously).
        # Switch at launch time: rosrun spot spot_base.py _detection_model:=yolov8
        self.detection_model = rospy.get_param("~detection_model", "yolov7-sam2")
        if self.detection_model not in ("yolov8", "yolov7-sam2", "v7+v8"):
            rospy.logwarn(f"Unknown detection_model '{self.detection_model}', falling back to yolov7-sam2")
            self.detection_model = "yolov7-sam2"

        # ROS
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        self.goal = [0., 0., 0.] # x,y,yaw
        # rospy.Subscriber("/navigation_SPOT/waypoints", PoseStamped, self.goal_pose_sub_callback)
        rospy.Subscriber("/spot/waypoint", PoseStamped, self.goal_pose_sub_callback)
        rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_pose_click_callback)
        self.pose_pub = rospy.Publisher('/spot/pose', PoseStamped, queue_size=10)
        self.odom_pub = rospy.Publisher('/spot/odom', Odometry, queue_size=10)
        self.img_pub = rospy.Publisher('/spot_image', Image, queue_size=10)

        # Teleop state — highest priority control (human-in-the-loop takeover)
        self.teleop_last_heartbeat = None
        self.teleop_timeout = 2.0  # seconds before teleop considered inactive
        self.teleop_was_active = False  # used to detect engage/release edges
        # Latest waypoint received while teleop is active; replayed on release.
        self.pending_goal_msg = None
        self.pending_goal_mode = None

        rospy.Subscriber("/spot/cmd_vel", Twist, self.cmd_vel_callback)
        rospy.Subscriber("/spot/teleop_active", Bool, self.teleop_active_callback)
        rospy.Subscriber("/spot/sit", Bool, self.sit_callback)
        rospy.Subscriber("/spot/stand", Bool, self.stand_callback)
        rospy.Subscriber("/spot/body_pose", Twist, self.body_pose_callback)
        # (08/28) planner 6-DoF posture bridge (roll/pitch never reached the API before)
        rospy.Subscriber("/spot/posture", PoseStamped, self.posture_callback)
        self.teleop_feedback_pub = rospy.Publisher('/spot/teleop_feedback', String, queue_size=10)

        # (09/07) software odometry reset. The Spot API (bosdyn-client 4.0.3) has
        # no RPC to reset the odom/vision frames (their origin is fixed at robot
        # boot; the only Reset RPC is power.ResetSafetyStop), so the reset is done
        # here: map_tform_vision_ re-bases the vision frame so that the robot's
        # pose at reset time becomes the ROS "map" origin (x=y=0, yaw=0; z is
        # kept unless ~reset_odom_z is true). Everything published (/spot/odom,
        # /spot/pose, TF map->spot_base) and every goal received in the map
        # frame goes through this transform, so the planner never sees the raw
        # vision frame. NOTE: the ouster LiDAR mapping node aligns its own map to
        # /spot/odom only during its init window -> reset BEFORE starting the
        # lidar stack, or restart it afterwards (/cloud_registered would be off).
        self.odom_reset_lock = threading.Lock()
        self.map_tform_vision = None    # SE3Pose, None = identity (raw vision frame)
        self.vision_tform_map = None
        self.reset_odom_z = rospy.get_param("~reset_odom_z", False)
        rospy.Subscriber("/spot/reset_odom", Bool, self.reset_odom_callback)
        rospy.Service("/spot/reset_odometry", Trigger, self.reset_odom_service)

        if rospy.get_param("~reset_odom_on_start", False):
            self.reset_odom("startup (~reset_odom_on_start)")

        # (09/07) rospy.Timer does NOT catch exceptions from its callback: one
        # raised RPC error kills the timer thread for good. That silently killed
        # move_status_check (run 02:50, t~36 s): every later rotation command
        # "never completed", no move command was ever sent again, the stale
        # rotate_flag blocked the next launch's first waypoint too. Guard both.
        rospy.Timer(rospy.Duration(0.03),
                    lambda ev: self._guarded("odom_pub_timer_callback", self.odom_pub_timer_callback, ev))
        rospy.Timer(rospy.Duration(0.05),
                    lambda ev: self._guarded("move_status_check_timer_callback", self.move_status_check_timer_callback, ev))

        # Initialize detectors with detection_model parameter for topic routing
        if self.detection_model == "yolov8":
            self.yolo = yolo_seg()
            rospy.loginfo("Initialized YOLOv8 detector only")
        elif self.detection_model == "yolov7-sam2":
            # SAM2 instance. Forward the dual-fisheye config explicitly so it can be set on spot_base
            # (rosrun spot spot_base.py _detection_model:=yolov7-sam2 _dual_fisheye:=true _fisheye_width:=1440).
            _dual = rospy.get_param("~dual_fisheye", False)
            _wf = int(rospy.get_param("~fisheye_width", 1440))
            self.yolov7_sam2_detector = YOLOv7(detection_model=self.detection_model, dual_fisheye=_dual, fisheye_width=_wf)
            rospy.loginfo("Initialized YOLOv7+SAM2 detector (dual_fisheye=%s, Wf=%d); visualization on /yolov7_sam2/visualization" % (_dual, _wf))
        elif self.detection_model == "v7+v8":
            # Initialize both detectors for parallel operation with shared topic routing
            _dual = rospy.get_param("~dual_fisheye", False)
            _wf = int(rospy.get_param("~fisheye_width", 1440))
            self.yolo = yolo_seg()
            self.yolov7_sam2_detector = YOLOv7(detection_model=self.detection_model, dual_fisheye=_dual, fisheye_width=_wf)
            rospy.loginfo("Both detectors will publish to /yolo/detection for unified detection stream (yolov7-sam2 dual_fisheye=%s)" % _dual)

        self.bridge = CvBridge()
        # spot.set_screen('pano_full')
        
        # 0825
        # self.startMonitor(spot.hostname, spot.robot)

        rospy.Timer(rospy.Duration(0.1), self.raw_img_callback)

    def set_mobility_params(self, max_x_vel, max_y_vel, max_yaw_vel, min_x_vel, min_y_vel, min_yaw_vel):
        speed_limit = SE2VelocityLimit(max_vel=SE2Velocity(linear=Vec2(x=max_x_vel, y=max_y_vel), angular=max_yaw_vel), min_vel=SE2Velocity(linear=Vec2(x=min_x_vel, y=min_y_vel), angular=min_yaw_vel))
        mobility_params = spot_command_pb2.MobilityParams(vel_limit=speed_limit)
        return mobility_params

    def startMonitor(self, hostname, robot, process=spot_webrtc.captureT):
        global webrtc_thread
        global shutdown_flag
        spot_webrtc.frameCount = 0
        spot_webrtc.frameR = None
        # spot.set_screen('mech_full')  # PTZ camera
        #spot.set_screen('digi_full')
        spot.set_screen('pano_full')
        current_screen = spot.get_screen()
        rospy.loginfo(f"Current screen mode: {current_screen}")
        # try:
        #     available_screens = spot.list_screens()
        #     rospy.loginfo(f"Available screen modes: {available_screens}")
            
        #     current_screen = spot.get_screen()
        #     rospy.loginfo(f"Current screen mode: {current_screen}")
            
        #     try:
        #         spot.set_screen('mech_full')
        #         spot.logger.info("Screen set to mech_full")
        #     except Exception as screen_error:
        #         robot.logger.warning(f"Failed to set screen: {screen_error}")

        # except Exception as e:
        #     rospy.logwarn(f"Failed to set pano view: {e}")
        #     rospy.loginfo("Continuing with default")


        spot_webrtc.frameCount = 0
        spot_webrtc.frameR = None
        # set up webrtc thread (capture only)
        if webrtc_thread is None:
            shutdown_flag = threading.Event()
            webrtc_thread = threading.Thread(
            target=spot_webrtc.start_webrtc, args=[shutdown_flag, hostname, robot.user_token, process],
            daemon=True)

        # start webrtc thread
        webrtc_thread.start()

        while not rospy.is_shutdown():
            c = cv2.waitKey(1)
            if c == 27:
                break
            if not webrtc_thread.is_alive():
                break
            elif spot_webrtc.frameCount == 0:
                tm1 = time.time()
                # print("-------------------------- frame count = 0 ----------------------")
                if spot_webrtc.frameR is None:
                    # print("-------------------- NO FRAME RECEIVED FROM QUEUE --------------------")
                    pass
            else:
                print("-----------------------IMAGE QUEUE READY-----------------------")
                self.img_received = True
                break

    def raw_img_callback(self, event):
        # publish ros image
        # print("publish ros img")
        if self.img_received:
            # self.rgb = spot_webrtc.rgbImage.copy()
            self.img = spot_webrtc.cvImage.copy()
            # Crop image to 1280x400, remove the upper part of the image
            # self.img = self.img[400:720, 0:1280]
            # Resize image resolution to original size
            # self.img = cv2.resize(self.img, (1280, 720))
            self.publish_image_to_ros(self.img)
            self.img_yolo = spot_webrtc.rgbImage.copy()
            # convert img_yolo to torch and move to cuda
            # self.img_yolo = cv2.cvtColor(self.img_yolo, cv2.COLOR_RGB2BGR)
            # self.img_yolo = torch.from_numpy(self.img_yolo).unsqueeze(0).float().to('cuda')

    def odom_pub_timer_callback(self, event):
        start_time = rospy.Time.now()
        pose_msg = PoseStamped()
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "map"

        odom_msg = Odometry()
        odom_msg.header.stamp = rospy.Time.now()
        odom_msg.header.frame_id = "map"
        odom_msg.child_frame_id = "spot_base"

        position, quaternion = self.get_location()
        # Set position
        pose_msg.pose.position.x = position.x
        pose_msg.pose.position.y = position.y
        pose_msg.pose.position.z = position.z

        # Set orientation
        pose_msg.pose.orientation.x = quaternion.x
        pose_msg.pose.orientation.y = quaternion.y
        pose_msg.pose.orientation.z = quaternion.z
        pose_msg.pose.orientation.w = quaternion.w

        # Set odom pos
        odom_msg.pose.pose.position.x = position.x
        odom_msg.pose.pose.position.y = position.y
        odom_msg.pose.pose.position.z = position.z

        # Set odom orientation
        odom_msg.pose.pose.orientation.x = quaternion.x
        odom_msg.pose.pose.orientation.y = quaternion.y
        odom_msg.pose.pose.orientation.z = quaternion.z
        odom_msg.pose.pose.orientation.w = quaternion.w

        # rospy.loginfo(pose_msg)
        self.pose_pub.publish(pose_msg)

        # rospy.loginfo(odom_msg)
        self.odom_pub.publish(odom_msg)
        # print(f"odom pub time: {rospy.Time.now() - start_time}")
        self.position = [position.x, position.y, position.z]
        
        # broadcast transform from map to spot_base
        tf = TransformStamped()
        tf.header.stamp = rospy.Time.now()
        tf.header.frame_id = "map"
        tf.child_frame_id = "spot_base"
        tf.transform.translation.x = position.x
        tf.transform.translation.y = position.y
        tf.transform.translation.z = position.z
        tf.transform.rotation.x = quaternion.x
        tf.transform.rotation.y = quaternion.y
        tf.transform.rotation.z = quaternion.z
        tf.transform.rotation.w = quaternion.w
        self.tf_broadcaster.sendTransform(tf)

    def _guarded(self, name, fn, event):
        try:
            fn(event)
        except Exception:  # pylint: disable=broad-except
            rospy.logerr_throttle(2.0, "%s raised, timer kept alive:\n%s" % (name, traceback.format_exc()))

    def is_teleop_active(self):
        if self.teleop_last_heartbeat is None:
            return False
        return (time.time() - self.teleop_last_heartbeat) < self.teleop_timeout

    def teleop_active_callback(self, msg):
        if msg.data:
            self.teleop_last_heartbeat = time.time()
        else:
            # Explicit release: drop heartbeat so is_teleop_active() returns False immediately
            self.teleop_last_heartbeat = None

    def cmd_vel_callback(self, msg):
        if abs(msg.linear.x) < 0.001 and abs(msg.linear.y) < 0.001 and abs(msg.angular.z) < 0.001:
            return  # don't send zero-velocity command — it causes stepping in place and overrides sit/stand
        # Refresh heartbeat only for non-zero velocity so the stop frame published
        # on key release does not re-engage teleop after /spot/teleop_active False is sent.
        self.teleop_last_heartbeat = time.time()
        velocity_cmd = RobotCommandBuilder.synchro_velocity_command(
            v_x=msg.linear.x,
            v_y=msg.linear.y,
            v_rot=msg.angular.z,
            params=self.mobility_params
        )
        spot.robot_command_client.robot_command(
            lease=None,
            command=velocity_cmd,
            end_time_secs=time.time() + 0.5
        )

    def sit_callback(self, msg):
        if msg.data:
            spot.sit()
            self.teleop_feedback_pub.publish(String("Sit command executed"))

    def stand_callback(self, msg):
        if msg.data:
            spot.stand()
            self.teleop_feedback_pub.publish(String("Stand command executed"))

    def body_pose_callback(self, msg):
        body_pose_cmd = RobotCommandBuilder.synchro_stand_command(
            body_height=msg.linear.z,
            footprint_R_body=bosdyn.geometry.EulerZXY(
                roll=msg.angular.x,
                pitch=msg.angular.y,
                yaw=msg.angular.z
            )
        )
        spot.robot_command_client.robot_command(
            lease=None,
            command=body_pose_cmd,
            end_time_secs=time.time() + 1.0
        )

    def posture_callback(self, msg):
        """(08/28) planner 6-DoF posture bridge: /spot/posture (PoseStamped,
        world-frame quaternion from sa_exploration_node) -> Spot synchro_stand
        body pose. The sim's spot_kinematic consumed this topic directly; the
        real driver only listened on /spot/body_pose (Twist), so planner
        roll/pitch NEVER reached the Spot API until this bridge. Pose xyz is
        IGNORED (position comes from /spot/waypoint); yaw becomes a
        footprint-relative offset from the current body yaw."""
        if self.is_teleop_active():
            rospy.loginfo_throttle(2.0, "Teleop active - ignoring /spot/posture")
            return
        q = msg.pose.orientation
        sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
        pitch = math.asin(sinp)
        yaw_world = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                               1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        cur_pos = None
        try:
            cur_pos, cur_q = self.get_location()
            cur_yaw = math.atan2(2.0 * (cur_q.w * cur_q.z + cur_q.x * cur_q.y),
                                 1.0 - 2.0 * (cur_q.y * cur_q.y + cur_q.z * cur_q.z))
            yaw_off = (yaw_world - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        except Exception:
            yaw_off = 0.0
        LIM = 0.52  # rad ~30 deg: Spot stand envelope == planner posture list max
        roll = max(-LIM, min(LIM, roll))
        pitch = max(-LIM, min(LIM, pitch))
        yaw_off = max(-LIM, min(LIM, yaw_off))
        rospy.loginfo("Posture cmd: roll %.1f pitch %.1f yaw_off %.1f deg",
                      math.degrees(roll), math.degrees(pitch), math.degrees(yaw_off))
        cmd = RobotCommandBuilder.synchro_stand_command(
            body_height=0.0,
            footprint_R_body=bosdyn.geometry.EulerZXY(roll=roll, pitch=pitch, yaw=yaw_off))
        spot.robot_command_client.robot_command(
            lease=None, command=cmd, end_time_secs=time.time() + 3.0)
        # (09/04) Spot runs ONE mobility command at a time: this stand command
        # PREEMPTS any in-flight se2 trajectory, and the robot never resumes a
        # preempted command on its own. The body pose also persists past
        # end_time_secs until the next mobility command. Without the reset
        # below, the planner's re-send of the SAME waypoint after its posture
        # dwell was dropped by the duplicate check in _process_goal_msg, the
        # dead cmd_id was polled forever, and the robot stayed tilted and
        # parked until a DIFFERENT waypoint arrived (12-15 s per posture in the
        # 20260904_135750 run, i.e. the planner's no-progress watchdog).
        self._forget_trajectory("posture command preempted the trajectory", cur_pos)
        self.teleop_feedback_pub.publish(String(
            "Posture r%.0f p%.0f y%.0f" % (math.degrees(roll), math.degrees(pitch), math.degrees(yaw_off))))

    def _current_position_goal(self, cur_pos=None):
        """[x, y, 0] of the robot right now, used to reset the duplicate-check
        cache (self.goal). Deliberately NOT [0, 0, 0]: if any stale path ever
        called send_move_command with the cached goal, [0, 0, 0] would walk the
        robot to the map origin, while the current position is a no-op. It is
        also never None, so the status timer (another thread) cannot crash on
        self.goal[0]."""
        if cur_pos is None:
            try:
                cur_pos, _ = self.get_location()
            except Exception:  # pylint: disable=broad-except
                cur_pos = None
        if cur_pos is not None:
            return [cur_pos.x, cur_pos.y, 0]
        if self.position is not None:
            return [self.position[0], self.position[1], 0]
        return [0., 0., 0.]

    def _forget_trajectory(self, reason, cur_pos=None):
        """Drop the tracked trajectory / rotation command ids and reset the
        duplicate-check cache to the current position, so the NEXT
        /spot/waypoint is accepted and re-issued as a fresh command even when
        it is identical to the last accepted goal. Used after anything that
        overrides the trajectory on the robot side (posture stand command,
        override feedback, teleop release)."""
        self.cmd_id = None
        self.rotate_cmd_id = None
        self.rotate_flag = False
        self.goal = self._current_position_goal(cur_pos)
        rospy.logwarn("%s: trajectory forgotten, duplicate-check cache reset to current position (%.2f, %.2f); "
                      "next /spot/waypoint will be re-issued", reason, self.goal[0], self.goal[1])

    def goal_pose_sub_callback(self, msg):
        if self.is_teleop_active():
            # Buffer the waypoint instead of dropping it; replay on teleop release.
            rospy.loginfo_throttle(2.0, "Teleop active — buffering /spot/waypoint for after release")
            self.pending_goal_msg = msg
            self.pending_goal_mode = "subscribe"
            return
        # Live waypoint takes precedence over any stale buffered one.
        self.pending_goal_msg = None
        self.pending_goal_mode = None
        self._process_goal_msg(msg, "subscribe")

    def goal_pose_click_callback(self, msg):
        if self.is_teleop_active():
            rospy.loginfo_throttle(2.0, "Teleop active — buffering /move_base_simple/goal for after release")
            self.pending_goal_msg = msg
            self.pending_goal_mode = "click"
            return
        self.pending_goal_msg = None
        self.pending_goal_mode = None
        self._process_goal_msg(msg, "click")

    def _process_goal_msg(self, msg, mode):
        """Shared goal handling for subscribe/click waypoint sources."""
        self.goal_mode = mode
        frame_name = VISION_FRAME_NAME

        if (self.goal is not None) and (self.goal[0] == msg.pose.position.x and self.goal[1] == msg.pose.position.y):
            rospy.loginfo("subscribed goal has not changed (x: %f, y: %f), do not update command",
                          self.goal[0], self.goal[1])
            return

        self.goal = [msg.pose.position.x, msg.pose.position.y, 0]
        [dx, dy, dyaw] = self.goal
        current_heading, current_x, current_y, self.heading = self.get_desired_heading(dx, dy)

        if math.sqrt((current_x - self.goal[0])**2 + (current_y - self.goal[1])**2) < self.reach_tolerance:
            rospy.loginfo("goal is too close to current position, skip move command")
            return

        rospy.loginfo(f"waypoint ({mode}): x: {self.goal[0]}, y: {self.goal[1]}")

        dyaw = self.heading
        if abs(current_heading - self.heading) < self.thresh_rotate_angle_diff:
            if self.rotate_flag or self.rotate_cmd_id is not None:
                # (09/07) a rotation from an EARLIER goal is superseded by this goal
                rospy.logwarn("new goal is already aligned: clearing stale rotate state (cmd %s)", self.rotate_cmd_id)
            self.rotate_flag = False
            self.rotate_cmd_id = None
            self.rotate_deadline = None
            self.send_move_command()
        else:
            if mode == "click":
                rospy.loginfo("yaw angle difference > 0.2, rotate before move.")
            self.rotate_flag = True
            vx, vy, vyaw = self._map_to_vision_se2(current_x, current_y, dyaw)
            rotate_cmd = RobotCommandBuilder.synchro_se2_trajectory_point_command(
                goal_x=vx, goal_y=vy, goal_heading=vyaw,
                frame_name=frame_name, params=self.mobility_params)

            rotate_end_time = 1.5 * (abs(current_heading - self.heading) / self.v_ang)
            rotate_end_time = min(10.0, rotate_end_time)
            self.rotate_cmd_id = spot.robot_command_client.robot_command(
                lease=None, command=rotate_cmd,
                end_time_secs=time.time() + rotate_end_time)
            self.rotate_deadline = time.time() + rotate_end_time + 2.0
            rospy.loginfo(f"rotation command request sent: {dyaw}")

    def send_move_command(self):
        global robot_command_client 
        global robot_state_client
        frame_name = VISION_FRAME_NAME
        [dx, dy, dyaw] = self.goal
        dyaw = self.heading

        # send move command after rotated to desired heading
        if self.rotate_flag == False:
            vx, vy, vyaw = self._map_to_vision_se2(dx, dy, dyaw)
            robot_cmd = RobotCommandBuilder.synchro_se2_trajectory_point_command(
                goal_x=vx, goal_y=vy, goal_heading=vyaw,
                frame_name=frame_name, params=self.mobility_params)
            # calculate move end time and send move cmd
            end_time = 2.0 * (math.sqrt((dx - self.position[0])**2 + (dy - self.position[1])**2)/self.v_lin)
            end_time = min(20.0, end_time)
            end_time = max(4.0, end_time)
            rospy.loginfo(f"move end time: {end_time}")
            self.cmd_id = spot.robot_command_client.robot_command(lease=None, command=robot_cmd,
                                                        end_time_secs=time.time() + end_time)
            rospy.loginfo(f"movement command request sent: {self.goal}") 
        else:
            rospy.loginfo("rotate flat is true. Do not execute move command")

    def _handle_teleop_transitions(self):
        """Detect teleop engage/release edges and react.

        On engage: actively preempt any in-flight BD trajectory so the robot
        does not keep chasing the old goal once the operator pauses cmd_vel,
        and forget the trajectory cmd ids so the autonomy state machine stops.

        On release: replay the latest waypoint received during teleop (if any)
        so navigation can resume seamlessly.
        """
        teleop_now = self.is_teleop_active()

        if teleop_now and not self.teleop_was_active:
            # Just engaged — preempt autonomy.
            if self.cmd_id is not None or self.rotate_cmd_id is not None:
                try:
                    stop_cmd = RobotCommandBuilder.stop_command()
                    spot.robot_command_client.robot_command(
                        lease=None, command=stop_cmd,
                        end_time_secs=time.time() + 1.0)
                    rospy.logwarn("Teleop engaged — preempted autonomous trajectory")
                except Exception as exc:  # pylint: disable=broad-except
                    rospy.logwarn(f"Failed to preempt trajectory on teleop engage: {exc}")
            self.cmd_id = None
            self.rotate_cmd_id = None
            self.rotate_flapending_msgg = False
            self.goal = None
            self.rotate_flag = False

        if (not teleop_now) and self.teleop_was_active:
            # Just released — resume from buffered waypoint if we have one.
            if self.pending_goal_msg is not None:
                pending_msg = self.pending_goal_msg
                pending_mode = self.pending_goal_mode
                self.pending_goal_msg = None
                self.pending_goal_mode = None
                # Reset cached goal so the duplicate-check in _process_goal_msg
                # does not reject this replay. (09/04) current position instead
                # of [0,0,0]: a stale goal can then never point at the map origin.
                self.goal = self._current_position_goal()
                rospy.logwarn("Teleop released — resuming with buffered waypoint")
                self._process_goal_msg(pending_msg, pending_mode)
            else:
                rospy.loginfo("Teleop released — waiting for next waypoint")

        self.teleop_was_active = teleop_now

    def move_status_check_timer_callback(self, event):
        # Always run transition logic so engage/release edges are handled even
        # when there is no active cmd id.
        self._handle_teleop_transitions()

        # While teleop has control, do not advance the autonomy state machine
        # (no feedback polling, no auto re-issuing of move commands).
        if self.is_teleop_active():
            return

        if not self.rotate_cmd_id and not self.cmd_id:
            # rospy.loginfo("no rotation and movement commands, skip move status check")
            return
        # elif self.rotate_cmd_id:
                # print(f"check rotation command id {self.rotate_cmd_id}")
        # elif self.cmd_id:
                # print(f"check move command id {self.cmd_id}")

        # check rotation status
        if self.rotate_cmd_id:
            # print(f"current desired heading: {self.heading}")
            current_heading = self.get_desired_heading(self.goal[0], self.goal[1])[0]
            # print(f"current heading: {current_heading}")

            rot_feedback = spot.robot_command_client.robot_command_feedback(self.rotate_cmd_id)
            rot_mobility_feedback = rot_feedback.feedback.synchronized_feedback.mobility_command_feedback
            rot_traj_feedback = rot_mobility_feedback.se2_trajectory_feedback

            if rot_mobility_feedback.status != RobotCommandFeedbackStatus.STATUS_PROCESSING:
                # print(f"current rotation command id {self.rotate_cmd_id}, status: {rot_mobility_feedback.status}")
                # (09/04) status 2 = STATUS_COMMAND_OVERRIDDEN: another mobility
                # command (posture stand, teleop, a newer waypoint) replaced this
                # rotation, it will never finish. Previously it fell through and
                # stayed pending forever. Do NOT chain the move command: whatever
                # overrode us owns the robot now; the next waypoint restarts us.
                if rot_mobility_feedback.status == RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN:
                    rospy.logwarn(f"rotate cmd {self.rotate_cmd_id} was overridden by another command; dropping it")
                    self.rotate_flag = False
                    self.rotate_cmd_id = None
                    return
                # if rotation command time out, print failed message and send move command
                if rot_mobility_feedback.status == 3:
                    # calculate the difference between current heading and desired heading
                    diff = abs(current_heading - self.heading)
                    if diff > self.thresh_rotate_angle_diff:
                        # if rotation command time out and not reaching the goal, print failed message
                        print(f"rotate cmd {self.rotate_cmd_id} failed due to time out. Send move cmd.")
                    else:
                        rospy.logwarn("Facing the desired heading within tolerance now. Send move cmd.")
                    # clear rotation command id
                    self.rotate_flag = False
                    self.rotate_cmd_id = None
                    # send move command
                    self.send_move_command()
            
            # send move command after rotation is done
            if (rot_traj_feedback.status == rot_traj_feedback.STATUS_AT_GOAL and
                    rot_traj_feedback.body_movement_status == rot_traj_feedback.BODY_STATUS_SETTLED):
                rospy.logwarn("Facing the desired heading now.")

                # clear rotation command id
                self.rotate_flag = False
                self.rotate_cmd_id = None
                self.rotate_deadline = None
                # send move command
                self.send_move_command()
            elif self.rotate_cmd_id is not None and self.rotate_deadline is not None and time.time() > self.rotate_deadline:
                # (09/07) neither AT_GOAL nor TIMED_OUT/OVERRIDDEN arrived within the
                # command's end time + 2 s: do not wait forever, go on with the move
                rospy.logwarn("rotate cmd %s gave no completion (mobility status %d, traj status %d) %.1f s past its end time; "
                              "abandoning the rotation and sending the move cmd",
                              self.rotate_cmd_id, rot_mobility_feedback.status, rot_traj_feedback.status,
                              time.time() - self.rotate_deadline + 2.0)
                self.rotate_flag = False
                self.rotate_cmd_id = None
                self.rotate_deadline = None
                self.send_move_command()
            elif self.rotate_cmd_id is not None and rot_mobility_feedback.status not in (
                    RobotCommandFeedbackStatus.STATUS_PROCESSING, RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN, 3):
                rospy.logwarn_throttle(2.0, "rotate cmd %s: unexpected mobility feedback status %d (traj status %d)",
                                       self.rotate_cmd_id, rot_mobility_feedback.status, rot_traj_feedback.status)

        # check movement status
        if not self.cmd_id:
            # rospy.loginfo("no command id, skip move status check")
            return
        if self.cmd_id:
            feedback = spot.robot_command_client.robot_command_feedback(self.cmd_id)
            mobility_feedback = feedback.feedback.synchronized_feedback.mobility_command_feedback
            traj_feedback = mobility_feedback.se2_trajectory_feedback
            if mobility_feedback.status != RobotCommandFeedbackStatus.STATUS_PROCESSING:
                # print(f"current move command id {self.cmd_id}, status: {mobility_feedback.status}")
                # (09/04) status 2 = STATUS_COMMAND_OVERRIDDEN: see the rotation
                # branch. Drop the dead id (and log it) instead of polling forever.
                if mobility_feedback.status == RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN:
                    diff = math.sqrt((self.position[0] - self.goal[0])**2 + (self.position[1] - self.goal[1])**2)
                    rospy.logwarn(f"move cmd {self.cmd_id} was overridden by another command; dropping it "
                                  f"(goal ({self.goal[0]:.2f}, {self.goal[1]:.2f}) still {diff:.2f} m away)")
                    self.cmd_id = None
                    return

                if mobility_feedback.status == 3:
                    # set reached goal tolerance to 0.15m
                    diff = math.sqrt((self.position[0] - self.goal[0])**2 + (self.position[1] - self.goal[1])**2)
                    if diff > self.reach_tolerance:
                        # if move command time out and not reaching the goal, print failed message
                        print(f"move cmd {self.cmd_id} failed due to time out. distance to goal is {diff}")
                    else:
                        rospy.logwarn("Reached goal within tolerance now.")
                    # clear move command id otherwise it's keep printing msg
                    self.cmd_id = None
            
            if (traj_feedback.status == traj_feedback.STATUS_AT_GOAL and
                    traj_feedback.body_movement_status == traj_feedback.BODY_STATUS_SETTLED):
                rospy.logwarn("Arrived at the goal.")
                self.cmd_id = None
                # in click mode, if goal is origin, sit
                if self.goal_mode == "click":
                    if (math.sqrt(self.goal[0]**2 + self.goal[1]**2) < 0.3):
                        spot.sit()
                        rospy.logwarn("click mode goal is origin, sit")

    def get_desired_heading(self, dx, dy):
        position, quaternion = self.get_location()
        current_x = position.x
        current_y = position.y
        current_rot = R.from_quat([quaternion.x, quaternion.y, quaternion.z, quaternion.w])
        current_yaw = current_rot.as_euler('xyz', degrees=False)[2]

        x = dx - current_x
        y = dy - current_y
        goal_yaw = math.atan2(y, x)
        # print(f"current yaw: {current_yaw}, goal yaw: {goal_yaw}")

        diff = abs(goal_yaw - current_yaw)
        if diff > math.pi:
            diff = 2*math.pi - diff
        # print(f"diff: {diff}")
        if math.pi/8 < diff < 3*math.pi/4:
            dyaw = goal_yaw
        else:
            dyaw = current_yaw
        # print(f"desired heading: {dyaw}")
        return current_yaw, current_x, current_y, dyaw

    def get_location(self):
        """Robot pose in the ROS map frame = (reset re-base) * vision_tform_body."""
        global robot_state_client

        curr_transforms = spot.robot_state_client.get_robot_state().kinematic_state.transforms_snapshot
        vision_tform_body = get_vision_tform_body(curr_transforms)
        with self.odom_reset_lock:
            map_tform_vision = self.map_tform_vision
        map_tform_body = vision_tform_body if map_tform_vision is None else map_tform_vision * vision_tform_body

        position = map_tform_body.position
        rot_quaternion = map_tform_body.rotation
        return position, rot_quaternion

    def _map_to_vision_se2(self, x, y, yaw):
        """Goal (x, y, yaw) given in the ROS map frame -> Spot VISION frame,
        which is the frame every se2 trajectory command is sent in."""
        with self.odom_reset_lock:
            vision_tform_map = self.vision_tform_map
        if vision_tform_map is None:
            return x, y, yaw
        vision_tform_goal = vision_tform_map * SE3Pose(x, y, 0.0, Quat.from_yaw(yaw))
        return vision_tform_goal.position.x, vision_tform_goal.position.y, vision_tform_goal.rotation.to_yaw()

    def reset_odom(self, reason):
        """Make the current body pose the map origin (x=y=0, yaw=0; z too if
        ~reset_odom_z). Gravity-aligned: only the yaw of the body is used so a
        pitched/rolled body at reset time does not tilt the map frame."""
        transforms = spot.robot_state_client.get_robot_state().kinematic_state.transforms_snapshot
        vision_tform_body = get_vision_tform_body(transforms)
        yaw = vision_tform_body.rotation.to_yaw()
        z = vision_tform_body.position.z if self.reset_odom_z else 0.0
        vision_tform_origin = SE3Pose(vision_tform_body.position.x, vision_tform_body.position.y, z, Quat.from_yaw(yaw))
        with self.odom_reset_lock:
            self.vision_tform_map = vision_tform_origin
            self.map_tform_vision = vision_tform_origin.inverse()
        rospy.logwarn("Odometry reset (%s): map origin set at vision (%.2f, %.2f, %.2f) yaw %.1f deg%s",
                      reason, vision_tform_body.position.x, vision_tform_body.position.y, vision_tform_body.position.z,
                      math.degrees(yaw), "" if self.reset_odom_z else " (z kept)")
        # the duplicate-check cache and any tracked goal are in the OLD map frame
        self._forget_trajectory("odometry reset")
        self.teleop_feedback_pub.publish(String("Odometry reset"))

    def reset_odom_callback(self, msg):
        if msg.data:
            try:
                self.reset_odom("/spot/reset_odom")
            except Exception as ex:  # pylint: disable=broad-except
                rospy.logerr("Odometry reset failed: %s", ex)

    def reset_odom_service(self, req):
        try:
            self.reset_odom("/spot/reset_odometry service")
            return TriggerResponse(success=True, message="odometry reset: current pose is now the map origin")
        except Exception as ex:  # pylint: disable=broad-except
            rospy.logerr("Odometry reset failed: %s", ex)
            return TriggerResponse(success=False, message=str(ex))

    def action(self):
        spot.stand()
        time.sleep(1.0)
        spot.sit()

    def endSpot(self):
        global p
        global webrtc_thread
        if webrtc_thread is not None:
            # stop webrtc capture thread        
            shutdown_flag.set()
            try:
                webrtc_thread.join()
            #print('Successfully saved webrtc images to local directory.')
            except KeyboardInterrupt:
                shutdown_flag.set()
                webrtc_thread.join(timeout=3.0)

        time.sleep(1.0)      
        spot.sit()
        rospy.loginfo("end spot")


    def move(self):
        try:
            return self.global_move()
        except Exception as exc:  # pylint: disable=broad-except
            logger = bosdyn.client.util.get_logger()
            logger.error("Spot move exception: %r", exc)
            return False

    def publish_image_to_ros(self,cv_img):
        try:
            ros_img = self.bridge.cv2_to_imgmsg(cv_img, encoding="bgr8")
            # print("test time delay")
            # print(rospy.Time.now())
            ros_img.header.stamp = rospy.Time.now() - rospy.Duration(0.25)
            # print(ros_img.header.stamp)
            self.img_pub.publish(ros_img)
        except CvBridgeError as e:
            print(e)

    def publish_yolo_img_to_ros(self,cv_img):
        try:
            ros_img = self.bridge.cv2_to_imgmsg(cv_img, encoding="bgr8")
            self.yolo_img_pub.publish(ros_img)
        except CvBridgeError as e:
            print(e)

    def publish_bbox(self, box, cat, conf):
        bbox_msg = Detection2DArray()
        bbox_msg.detections = []

        for i in range(len(box)):
            bbox = Detection2D()

            bbox.bbox.center.x = (int(box[i][0]) + int(box[i][2])) / 2
            bbox.bbox.center.y = (int(box[i][1]) + int(box[i][3])) / 2
            bbox.bbox.size_x = abs(int(box[i][2]) - int(box[i][0]))
            bbox.bbox.size_y = abs(int(box[i][3]) - int(box[i][1]))

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.id = int(cat[i])
            hypothesis.score = conf[i]
            bbox.results.append(hypothesis)
            
            bbox_msg.detections.append(bbox)
            bbox_msg.header.stamp = rospy.Time.now()
            bbox_msg.header.frame_id = 'yolo_bbox'

        self.bbox_pub.publish(bbox_msg)

    def publish_sem_label(self, model, cat):
        labels_msg = SemanticLabel()
        labels_msg.ids = []
        labels_msg.labels = []

        for i in range(len(cat)):
            cat_id = int(cat[i])
            label = model.names[int(cat[i])]

            labels_msg.ids.append(cat_id)
            labels_msg.labels.append(label)

        self.label_pub.publish(labels_msg)

    def goal_reached_callback(self, status):
        pass

    def path_callback(self, path_msg):
        self.move()

if __name__ == '__main__':
    while True:
        if spot.connect():
            break
        else:
            print("connection fails")

    print("begin")
    rospy.init_node('spot_base', anonymous=True)

    def _shutdown_hook():
        try:
            spot.disconnect()
        except Exception as exc:  # pylint: disable=broad-except
            rospy.logwarn("Spot disconnect failed during shutdown: %s", exc)

    rospy.on_shutdown(_shutdown_hook)

    spot_move_base = spotMoveBase()
    
    rospy.spin()
