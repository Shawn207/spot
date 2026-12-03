#!/usr/bin/env python3
"""Detector node (independent of spot_base.py, no Spot connection needed).

  rosrun spot yolo_detector.py                          # default_model of config/detectors.yaml
  rosrun spot yolo_detector.py _detection_model:=yolov8

Subscribes the image_topic of config/detectors.yaml and publishes
/yolo/detection (frame_id "<backend>_detections"), /yolo/mask and
/yolo/visualization. Model, weights and threshold can be changed at runtime
with rqt_reconfigure / dynparam. Backends live in src/spot/detection/.
"""

import rospy

from spot.detection.detection_manager import DetectorManager


def main():
    rospy.init_node("yolo_detector", anonymous=True)
    manager = DetectorManager(topic_prefix=rospy.get_param("~topic_prefix", "/yolo"))
    rospy.on_shutdown(manager.shutdown)
    rospy.loginfo(f"Detector node running: {manager.active_backends}")
    rospy.spin()


if __name__ == "__main__":
    main()
