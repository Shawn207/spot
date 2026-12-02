#!/usr/bin/env python3
"""Standalone detector node (no Spot connection needed).

The YOLOv7+SAM2 implementation moved to src/spot/detection/yolov7_sam2_backend.py.
This script now runs the same DetectorManager that spot_base.py embeds, so it
is handy for testing detectors with recorded or published images:

  rosrun spot yolov7_sam2_node.py                          # YOLOv7+SAM2
  rosrun spot yolov7_sam2_node.py _detection_model:=yolov8
  rosrun spot img_pub.py                                   # or any /spot_image source

Publishes /yolo/detection (frame_id "yolov7_sam2_detections" for this backend),
/yolo/mask and /yolo/visualization. All parameters can be changed at runtime
with rqt_reconfigure / dynparam.

Do NOT run it together with spot_base.py: both would publish the same topics.
"""

import rospy

from spot.detection.detection_manager import DetectorManager


def main():
    rospy.init_node("yolov7_sam2_immediate_detector", anonymous=True)
    if not rospy.has_param("~detection_model"):
        rospy.set_param("~detection_model", "yolov7-sam2")
    manager = DetectorManager(image_topic=rospy.get_param("~image_topic", "/spot_image"),
                              topic_prefix=rospy.get_param("~topic_prefix", "/yolo"))
    rospy.on_shutdown(manager.shutdown)
    rospy.loginfo(f"Detector node running: {manager.active_backends}")
    rospy.spin()


if __name__ == "__main__":
    main()
