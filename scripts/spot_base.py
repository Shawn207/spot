#!/usr/bin/env python3
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped, Twist, TransformStamped
from std_msgs.msg import String, Bool
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger
import tf2_ros
import spot.spot_spot as spot
import spot.spot_webrtc as spot_webrtc

import cv2
import time
import math
import threading
import traceback
import bosdyn.geometry
from bosdyn.client.math_helpers import Quat, SE3Pose
from bosdyn.client.frame_helpers import get_vision_tform_body, VISION_FRAME_NAME
from bosdyn.client.robot_command import RobotCommandBuilder
from bosdyn.api.basic_command_pb2 import RobotCommandFeedbackStatus
from bosdyn.api.geometry_pb2 import SE2Velocity, SE2VelocityLimit, Vec2
from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2
from bosdyn.client.exceptions import ServiceUnavailableError

from scipy.spatial.transform import Rotation as R


webrtc_thread = None
shutdown_flag = None

class spotMoveBase(Node):
    def __init__(self):
        super().__init__('spot_base')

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

        # ROS
        # Like rospy, every subscriber / timer callback runs in its own thread
        # (one callback group each + the MultiThreadedExecutor in main), so a
        # blocking callback (spot.sit(), an RPC) does not stall the odometry.
        # _guarded: an exception raised by a callback is logged and the node
        # keeps running (in rclpy it would otherwise end spin() and the driver).
        def subscribe(msg_type, topic, callback):
            self.create_subscription(msg_type, topic, self._guarded(callback), 10,
                                     callback_group=MutuallyExclusiveCallbackGroup())

        def timer(period, callback):
            self.create_timer(period, self._guarded(callback), callback_group=MutuallyExclusiveCallbackGroup())

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.goal = [0., 0., 0.] # x,y,yaw
        # subscribe(PoseStamped, "/navigation_SPOT/waypoints", self.goal_pose_sub_callback)
        subscribe(PoseStamped, "/spot/waypoint", self.goal_pose_sub_callback)
        # RViz2 "2D Goal Pose" (/move_base_simple/goal in ROS 1)
        subscribe(PoseStamped, "/goal_pose", self.goal_pose_click_callback)
        self.pose_pub = self.create_publisher(PoseStamped, '/spot/pose', 10)
        self.odom_pub = self.create_publisher(Odometry, '/spot/odom', 10)
        self.img_pub = self.create_publisher(Image, '/spot_image', 10)

        # Teleop state — highest priority control (human-in-the-loop takeover)
        self.teleop_last_heartbeat = None
        self.teleop_timeout = 2.0  # seconds before teleop considered inactive
        self.teleop_was_active = False  # used to detect engage/release edges
        # Latest waypoint received while teleop is active; replayed on release.
        self.pending_goal_msg = None
        self.pending_goal_mode = None

        subscribe(Twist, "/spot/cmd_vel", self.cmd_vel_callback)
        subscribe(Bool, "/spot/teleop_active", self.teleop_active_callback)
        subscribe(Bool, "/spot/sit", self.sit_callback)
        subscribe(Bool, "/spot/stand", self.stand_callback)
        subscribe(Twist, "/spot/body_pose", self.body_pose_callback)
        # (08/28) planner 6-DoF posture bridge (roll/pitch never reached the API before)
        subscribe(PoseStamped, "/spot/posture", self.posture_callback)
        self.teleop_feedback_pub = self.create_publisher(String, '/spot/teleop_feedback', 10)

        # (09/07) software odometry reset. The Spot API (bosdyn-client 4.0.3) has
        # no RPC to reset the odom/vision frames (their origin is fixed at robot
        # boot; the only Reset RPC is power.ResetSafetyStop), so the reset is done
        # here: map_tform_vision_ re-bases the vision frame so that the robot's
        # pose at reset time becomes the ROS "map" origin (x=y=0, yaw=0; z is
        # kept unless reset_odom_z is true). Everything published (/spot/odom,
        # /spot/pose, TF map->spot_base) and every goal received in the map
        # frame goes through this transform, so the planner never sees the raw
        # vision frame. NOTE: the ouster LiDAR mapping node aligns its own map to
        # /spot/odom only during its init window -> reset BEFORE starting the
        # lidar stack, or restart it afterwards (/cloud_registered would be off).
        self.odom_reset_lock = threading.Lock()
        self.map_tform_vision = None    # SE3Pose, None = identity (raw vision frame)
        self.vision_tform_map = None
        self.reset_odom_z = self.declare_parameter("reset_odom_z", False).value
        subscribe(Bool, "/spot/reset_odom", self.reset_odom_callback)
        self.create_service(Trigger, "/spot/reset_odometry", self.reset_odom_service,
                            callback_group=MutuallyExclusiveCallbackGroup())

        if self.declare_parameter("reset_odom_on_start", False).value:
            self.reset_odom("startup (reset_odom_on_start)")

        # (09/07) an RPC error raised in a timer callback must not stop the
        # timer. That silently killed move_status_check in ROS 1 (run 02:50,
        # t~36 s): every later rotation command "never completed", no move
        # command was ever sent again, the stale rotate_flag blocked the next
        # launch's first waypoint too. timer() guards both.
        timer(0.03, self.odom_pub_timer_callback)
        timer(0.05, self.move_status_check_timer_callback)

        # Detection is its own node now: ros2 run spot yolo_detector.py

        self.bridge = CvBridge()
        # spot.set_screen('pano_full')

        # 0825
        # self.startMonitor(spot.hostname, spot.robot)

        timer(0.1, self.raw_img_callback)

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
        try:
            spot.set_screen('pano_full')
        except ServiceUnavailableError:
            self.get_logger().warn("Spot CAM compositor service unavailable. Skipping screen setup.")
        current_screen = spot.get_screen()
        self.get_logger().info(f"Current screen mode: {current_screen}")
        # try:
        #     available_screens = spot.list_screens()
        #     self.get_logger().info(f"Available screen modes: {available_screens}")

        #     current_screen = spot.get_screen()
        #     self.get_logger().info(f"Current screen mode: {current_screen}")

        #     try:
        #         spot.set_screen('mech_full')
        #         spot.logger.info("Screen set to mech_full")
        #     except Exception as screen_error:
        #         robot.logger.warning(f"Failed to set screen: {screen_error}")

        # except Exception as e:
        #     self.get_logger().warn(f"Failed to set pano view: {e}")
        #     self.get_logger().info("Continuing with default")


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

        while rclpy.ok():
            c = cv2.waitKey(1)
            if c == 27:
                break
            if not webrtc_thread.is_alive():
                break
            elif spot_webrtc.frameCount == 0:
                # print("-------------------------- frame count = 0 ----------------------")
                if spot_webrtc.frameR is None:
                    # print("-------------------- NO FRAME RECEIVED FROM QUEUE --------------------")
                    pass
            else:
                print("-----------------------IMAGE QUEUE READY-----------------------")
                self.img_received = True
                break

    def raw_img_callback(self):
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
            # convert img_yolo to torch and move to cuda
            # self.img_yolo = cv2.cvtColor(self.img_yolo, cv2.COLOR_RGB2BGR)
            # self.img_yolo = torch.from_numpy(self.img_yolo).unsqueeze(0).float().to('cuda')

    def odom_pub_timer_callback(self):
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "map"

        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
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

        # self.get_logger().info(str(pose_msg))
        self.pose_pub.publish(pose_msg)

        # self.get_logger().info(str(odom_msg))
        self.odom_pub.publish(odom_msg)
        self.position = [position.x, position.y, position.z]

        # broadcast transform from map to spot_base
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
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

    def _guarded(self, fn):
        def callback(*args):
            try:
                fn(*args)
            except Exception:  # pylint: disable=broad-except
                self.get_logger().error("%s raised, node kept alive:\n%s" % (fn.__name__, traceback.format_exc()),
                                        throttle_duration_sec=2.0)
        return callback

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
            self.teleop_feedback_pub.publish(String(data="Sit command executed"))

    def stand_callback(self, msg):
        if msg.data:
            spot.stand()
            self.teleop_feedback_pub.publish(String(data="Stand command executed"))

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
            self.get_logger().info("Teleop active - ignoring /spot/posture", throttle_duration_sec=2.0)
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
        self.get_logger().info("Posture cmd: roll %.1f pitch %.1f yaw_off %.1f deg"
                               % (math.degrees(roll), math.degrees(pitch), math.degrees(yaw_off)))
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
            data="Posture r%.0f p%.0f y%.0f" % (math.degrees(roll), math.degrees(pitch), math.degrees(yaw_off))))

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
        self.get_logger().warn("%s: trajectory forgotten, duplicate-check cache reset to current position (%.2f, %.2f); "
                               "next /spot/waypoint will be re-issued" % (reason, self.goal[0], self.goal[1]))

    def goal_pose_sub_callback(self, msg):
        if self.is_teleop_active():
            # Buffer the waypoint instead of dropping it; replay on teleop release.
            self.get_logger().info("Teleop active — buffering /spot/waypoint for after release", throttle_duration_sec=2.0)
            self.pending_goal_msg = msg
            self.pending_goal_mode = "subscribe"
            return
        # Live waypoint takes precedence over any stale buffered one.
        self.pending_goal_msg = None
        self.pending_goal_mode = None
        self._process_goal_msg(msg, "subscribe")

    def goal_pose_click_callback(self, msg):
        if self.is_teleop_active():
            self.get_logger().info("Teleop active — buffering /goal_pose for after release", throttle_duration_sec=2.0)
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
            self.get_logger().info("subscribed goal has not changed (x: %f, y: %f), do not update command"
                                   % (self.goal[0], self.goal[1]))
            return

        self.goal = [msg.pose.position.x, msg.pose.position.y, 0]
        [dx, dy, dyaw] = self.goal
        current_heading, current_x, current_y, self.heading, turn = self.get_desired_heading(dx, dy)

        if math.sqrt((current_x - self.goal[0])**2 + (current_y - self.goal[1])**2) < self.reach_tolerance:
            self.get_logger().info("goal is too close to current position, skip move command")
            return

        self.get_logger().info(f"waypoint ({mode}): x: {self.goal[0]}, y: {self.goal[1]}")

        dyaw = self.heading
        if turn == 0.0:
            if self.rotate_flag or self.rotate_cmd_id is not None:
                # (09/07) a rotation from an EARLIER goal is superseded by this goal
                self.get_logger().warn("new goal is already aligned: clearing stale rotate state (cmd %s)" % self.rotate_cmd_id)
            self.rotate_flag = False
            self.rotate_cmd_id = None
            self.rotate_deadline = None
            self.send_move_command()
        else:
            if mode == "click":
                self.get_logger().info("yaw angle difference > pi/8, rotate before move.")
            self.rotate_flag = True
            vx, vy, vyaw = self._map_to_vision_se2(current_x, current_y, dyaw)
            rotate_cmd = RobotCommandBuilder.synchro_se2_trajectory_point_command(
                goal_x=vx, goal_y=vy, goal_heading=vyaw,
                frame_name=frame_name, params=self.mobility_params)

            rotate_end_time = 1.5 * (abs(turn) / self.v_ang)
            rotate_end_time = min(10.0, rotate_end_time)
            self.rotate_cmd_id = spot.robot_command_client.robot_command(
                lease=None, command=rotate_cmd,
                end_time_secs=time.time() + rotate_end_time)
            self.rotate_deadline = time.time() + rotate_end_time + 2.0
            self.get_logger().info(f"rotation command request sent: {dyaw}")

    def send_move_command(self):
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
            self.get_logger().info(f"move end time: {end_time}")
            self.cmd_id = spot.robot_command_client.robot_command(lease=None, command=robot_cmd,
                                                        end_time_secs=time.time() + end_time)
            self.get_logger().info(f"movement command request sent: {self.goal}")
        else:
            self.get_logger().info("rotate flat is true. Do not execute move command")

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
                    self.get_logger().warn("Teleop engaged — preempted autonomous trajectory")
                except Exception as exc:  # pylint: disable=broad-except
                    self.get_logger().warn(f"Failed to preempt trajectory on teleop engage: {exc}")
            self.cmd_id = None
            self.rotate_cmd_id = None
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
                self.get_logger().warn("Teleop released — resuming with buffered waypoint")
                self._process_goal_msg(pending_msg, pending_mode)
            else:
                self.get_logger().info("Teleop released — waiting for next waypoint")

        self.teleop_was_active = teleop_now

    def move_status_check_timer_callback(self):
        # Always run transition logic so engage/release edges are handled even
        # when there is no active cmd id.
        self._handle_teleop_transitions()

        # While teleop has control, do not advance the autonomy state machine
        # (no feedback polling, no auto re-issuing of move commands).
        if self.is_teleop_active():
            return

        if not self.rotate_cmd_id and not self.cmd_id:
            # self.get_logger().info("no rotation and movement commands, skip move status check")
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
                    self.get_logger().warn(f"rotate cmd {self.rotate_cmd_id} was overridden by another command; dropping it")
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
                        self.get_logger().warn("Facing the desired heading within tolerance now. Send move cmd.")
                    # clear rotation command id
                    self.rotate_flag = False
                    self.rotate_cmd_id = None
                    # send move command
                    self.send_move_command()

            # send move command after rotation is done
            if (rot_traj_feedback.status == rot_traj_feedback.STATUS_AT_GOAL and
                    rot_traj_feedback.body_movement_status == rot_traj_feedback.BODY_STATUS_SETTLED):
                self.get_logger().warn("Facing the desired heading now.")

                # clear rotation command id
                self.rotate_flag = False
                self.rotate_cmd_id = None
                self.rotate_deadline = None
                # send move command
                self.send_move_command()
            elif self.rotate_cmd_id is not None and self.rotate_deadline is not None and time.time() > self.rotate_deadline:
                # (09/07) neither AT_GOAL nor TIMED_OUT/OVERRIDDEN arrived within the
                # command's end time + 2 s: do not wait forever, go on with the move
                self.get_logger().warn("rotate cmd %s gave no completion (mobility status %d, traj status %d) %.1f s past its end time; "
                                       "abandoning the rotation and sending the move cmd"
                                       % (self.rotate_cmd_id, rot_mobility_feedback.status, rot_traj_feedback.status,
                                          time.time() - self.rotate_deadline + 2.0))
                self.rotate_flag = False
                self.rotate_cmd_id = None
                self.rotate_deadline = None
                self.send_move_command()
            elif self.rotate_cmd_id is not None and rot_mobility_feedback.status not in (
                    RobotCommandFeedbackStatus.STATUS_PROCESSING, RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN, 3):
                self.get_logger().warn("rotate cmd %s: unexpected mobility feedback status %d (traj status %d)"
                                       % (self.rotate_cmd_id, rot_mobility_feedback.status, rot_traj_feedback.status),
                                       throttle_duration_sec=2.0)

        # check movement status
        if not self.cmd_id:
            # self.get_logger().info("no command id, skip move status check")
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
                    self.get_logger().warn(f"move cmd {self.cmd_id} was overridden by another command; dropping it "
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
                        self.get_logger().warn("Reached goal within tolerance now.")
                    # clear move command id otherwise it's keep printing msg
                    self.cmd_id = None

            if (traj_feedback.status == traj_feedback.STATUS_AT_GOAL and
                    traj_feedback.body_movement_status == traj_feedback.BODY_STATUS_SETTLED):
                self.get_logger().warn("Arrived at the goal.")
                self.cmd_id = None
                # in click mode, if goal is origin, sit
                if self.goal_mode == "click":
                    if (math.sqrt(self.goal[0]**2 + self.goal[1]**2) < 0.3):
                        spot.sit()
                        self.get_logger().warn("click mode goal is origin, sit")

    def get_desired_heading(self, dx, dy):
        position, quaternion = self.get_location()
        current_x = position.x
        current_y = position.y
        current_rot = R.from_quat([quaternion.x, quaternion.y, quaternion.z, quaternion.w])
        current_yaw = current_rot.as_euler('xyz', degrees=False)[2]

        x = dx - current_x
        y = dy - current_y
        # transform target into body frame (yaw only): bx>0 front / bx<0 behind, by>0 left / by<0 right
        bx = math.cos(current_yaw) * x + math.sin(current_yaw) * y
        by = -math.sin(current_yaw) * x + math.cos(current_yaw) * y
        turn = math.atan2(by, bx)       # target angle relative to body heading, in (-pi, pi]

        # decide turning angle and turning direction (pos=left, neg=right)
        if abs(turn) > math.pi / 2:     # target x<0 → butt aim for target, move backward
            turn -= math.copysign(math.pi, turn)
        if abs(turn) <= math.pi / 8:    # small difference → no in-place rotation
            turn = 0.0

        # convert back to map frame heading, wrapped to (-pi, pi]
        desired_yaw = math.atan2(math.sin(current_yaw + turn), math.cos(current_yaw + turn))
        return current_yaw, current_x, current_y, desired_yaw, turn

    def get_location(self):
        """Robot pose in the ROS map frame = (reset re-base) * vision_tform_body."""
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
        reset_odom_z). Gravity-aligned: only the yaw of the body is used so a
        pitched/rolled body at reset time does not tilt the map frame."""
        transforms = spot.robot_state_client.get_robot_state().kinematic_state.transforms_snapshot
        vision_tform_body = get_vision_tform_body(transforms)
        yaw = vision_tform_body.rotation.to_yaw()
        z = vision_tform_body.position.z if self.reset_odom_z else 0.0
        vision_tform_origin = SE3Pose(vision_tform_body.position.x, vision_tform_body.position.y, z, Quat.from_yaw(yaw))
        with self.odom_reset_lock:
            self.vision_tform_map = vision_tform_origin
            self.map_tform_vision = vision_tform_origin.inverse()
        self.get_logger().warn("Odometry reset (%s): map origin set at vision (%.2f, %.2f, %.2f) yaw %.1f deg%s"
                               % (reason, vision_tform_body.position.x, vision_tform_body.position.y, vision_tform_body.position.z,
                                  math.degrees(yaw), "" if self.reset_odom_z else " (z kept)"))
        # the duplicate-check cache and any tracked goal are in the OLD map frame
        self._forget_trajectory("odometry reset")
        self.teleop_feedback_pub.publish(String(data="Odometry reset"))

    def reset_odom_callback(self, msg):
        if msg.data:
            try:
                self.reset_odom("/spot/reset_odom")
            except Exception as ex:  # pylint: disable=broad-except
                self.get_logger().error("Odometry reset failed: %s" % ex)

    def reset_odom_service(self, request, response):
        try:
            self.reset_odom("/spot/reset_odometry service")
            response.success, response.message = True, "odometry reset: current pose is now the map origin"
        except Exception as ex:  # pylint: disable=broad-except
            self.get_logger().error("Odometry reset failed: %s" % ex)
            response.success, response.message = False, str(ex)
        return response

    def publish_image_to_ros(self,cv_img):
        try:
            ros_img = self.bridge.cv2_to_imgmsg(cv_img, encoding="bgr8")
            # print("test time delay")
            ros_img.header.stamp = (self.get_clock().now() - Duration(seconds=0.25)).to_msg()
            # print(ros_img.header.stamp)
            self.img_pub.publish(ros_img)
        except CvBridgeError as e:
            print(e)

def main():
    while True:
        if spot.connect():
            break
        else:
            print("connection fails")

    print("begin")
    rclpy.init()
    spot_move_base = spotMoveBase()
    executor = MultiThreadedExecutor()
    executor.add_node(spot_move_base)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            spot.disconnect()
        except Exception as exc:  # pylint: disable=broad-except
            print(f"Spot disconnect failed during shutdown: {exc}")
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
