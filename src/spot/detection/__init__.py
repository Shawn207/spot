"""Pluggable object-detector framework.

Layers:
  detection_base.py    - DetectorBackend interface + Detection data type (no ROS)
  yolov8_backend.py, yolov7_sam2_backend.py - the two backends
  detection_manager.py - DetectorManager (the ROS 2 node: topics, parameters,
                   runtime switching), the BACKENDS name -> class table, and the
                   Detection list -> ROS messages / visualization helpers

Importing this package must stay cheap: do not import torch, ultralytics or
SAM2 here. Backends are imported lazily by detection_manager.get_backend().
"""

from spot.detection.detection_base import Detection, DetectorBackend

__all__ = ["Detection", "DetectorBackend"]
