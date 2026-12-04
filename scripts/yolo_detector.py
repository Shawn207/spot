#!/usr/bin/env python3
"""Detector node (independent of spot_base.py, no Spot connection needed).

  ros2 run spot yolo_detector.py                          # default_model of config/detectors.yaml
  ros2 run spot yolo_detector.py --ros-args -p detection_model:=yolov8

Subscribes the image_topic of config/detectors.yaml and publishes
/yolo/detection (frame_id "<backend>_detections"), /yolo/mask and
/yolo/visualization. Model, weights and threshold can be changed at runtime
with ros2 param set / rqt_reconfigure. Backends live in src/spot/detection/.
"""

import rclpy
from rclpy.executors import ExternalShutdownException

from spot.detection.detection_manager import DetectorManager


def main():
    rclpy.init()
    manager = DetectorManager()
    manager.get_logger().info(f"Detector node running: {manager.active_backends}")
    try:
        rclpy.spin(manager)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():  # a publish cut off by Ctrl+C raises RCLError: not an error
            raise
    finally:
        manager.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
