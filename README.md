# Spot ROS 2 Package

ROS 2 Humble driver and control stack for the Boston Dynamics Spot robot
(port of the ROS 1 Noetic package `spot`, same nodes, topics and layout).

---

## Table of Contents
- [Environment Setup](#environment-setup)
- [Connect to Spot](#connect-to-spot)
- [Control Modes and Priority](#control-modes-and-priority)
- [Running Nodes](#running-nodes)
- [Keyboard Teleop Controls](#keyboard-teleop-controls)
- [Object Detection](#object-detection)
- [Published / Subscribed Topics](#published--subscribed-topics)
- [Differences from the ROS 1 package](#differences-from-the-ros-1-package)

---

## Environment Setup

Add to `~/.bashrc` (same values as for the ROS 1 package):
```bash
export BOSDYN_CLIENT_USERNAME=<user>
export BOSDYN_CLIENT_PASSWORD=<password>
```

Install dependencies and build:
```bash
sudo apt install ros-humble-vision-msgs ros-humble-cv-bridge ros-humble-tf2-ros

cd ~/ros_humble_spot_test/spot_ws/src/spot/src/spot
pip install -r requirements.txt
pip install --no-deps yolov7detect                  # yolov7-sam2 backend
pip install --no-deps --no-build-isolation sam2     # yolov7-sam2 backend

cd ~/ros_humble_spot_test/spot_ws
colcon build --symlink-install
source install/setup.bash
```

Build with `--symlink-install`: scripts, python modules, `config/` and
`models/` are then links to the sources, so edits take effect without
rebuilding (a new file needs a rebuild).

Model weights go in `models/` (not in git): `best.7.10.pt`, `yolov8m-seg.pt`,
`sam2.1_hiera_tiny.pt`, and any custom weights.

---

## Connect to Spot

| Method | IP Address |
|--------|-----------|
| Ethernet via Spot Dock | `192.168.50.3` |
| Ethernet via rear connector | `10.0.0.3` |
| Spot Wi-Fi | `192.168.80.3` |

To switch connection method, edit the address in two files:
```python
# src/spot/spot_spot.py
hostname = '<IP ADDRESS>'

# src/spot/estop_nogui.py
argv.append("<IP ADDRESS>")
```

**Always start the E-Stop before any other node:**
```bash
cd ~/ros_humble_spot_test/spot_ws/src/spot/src/spot
python3 estop_nogui.py
```

---

## Control Modes and Priority

Three control modes are supported. **Priority is fixed** — higher modes override lower ones while active:

| Priority | Mode | Trigger | Description |
|----------|------|---------|-------------|
| **1 (Highest)** | Keyboard Teleop | movement keys in `spot_teleop_keyboard.py` | Direct velocity commands; overrides all other inputs while active |
| **2** | RViz Click | `2D Goal Pose` in RViz2 → `/goal_pose` | Single-goal trajectory commands |
| **3 (Lowest)** | Autonomous Planner | planner → `/spot/waypoint` | Exploration and navigation goals |

**How the override works:** while movement keys are held, the teleop node
publishes `/spot/cmd_vel` and `/spot/teleop_active` = true at 10 Hz. As long as
that is fresh (< 2 s old), `spot_base.py` stops the running trajectory and
holds back incoming `/spot/waypoint` and `/goal_pose` goals; the latest one is
replayed when the keys are released (`/spot/teleop_active` = false).

---

## Running Nodes

Every terminal: `source ~/ros_humble_spot_test/spot_ws/install/setup.bash`.

```bash
# Terminal 1 — E-Stop (always first)
cd ~/ros_humble_spot_test/spot_ws/src/spot/src/spot && python3 estop_nogui.py

# Terminal 2 — Main driver (odometry, waypoint control)
ros2 run spot spot_base.py

# Detector (own node, see "Object Detection")
ros2 run spot yolo_detector.py

# Keyboard teleop (highest priority), in its own terminal
ros2 run spot spot_teleop_keyboard.py
```

Press ESC in the teleop terminal to quit it. `webrtc.log` is written to the
directory a node is started from.

---

## Keyboard Teleop Controls

The teleop node uses `termios`/stdin so it works over **SSH without X11**.

| Key | Action |
|-----|--------|
| `W` / `S` | Forward / Backward |
| `A` / `D` | Strafe Left / Right |
| `Q` / `E` | Rotate Left / Right |
| `R` / `F` | Increase / Decrease body height (limit ±10 cm) |
| `I` / `K` | Pitch forward / backward |
| `J` / `L` | Roll left / right |
| `,` / `.` | Body yaw left / right (limit ±25°) |
| `H` | Reset body pose to default |
| `Z` | Sit |
| `X` | Stand |
| `Space` | Emergency stop (zero all velocity) |
| `+` / `-` | Increase / Decrease speed |
| `ESC` or `Ctrl+C` | Exit teleop (returns control to planner/RViz) |

**Multi-key movement:** W+Q, A+E, etc. are combinable — each movement key tracks its own hold timestamp (250 ms expiry).

Default speed: **0.3 m/s linear**, **0.2 rad/s angular**.

---

## Object Detection

Detection is its own node, `yolo_detector.py`, independent of `spot_base.py`.
It runs a pluggable framework in `src/spot/detection/`; the backend and its
weights can be switched **at runtime** without restarting the node.

| `detection_model` | What runs |
|-------------------|-----------|
| `yolov7-sam2` (default) | YOLOv7 boxes + SAM2 tiny masks — weights `models/best.7.10.pt` |
| `yolov8` | YOLOv8-seg — weights `models/yolov8m-seg.pt` |
| `v7+v8` | both; each publishes its own `Detection2DArray` on the same topic |

Missing weights are reported and the node keeps running; nothing is downloaded
unless `-p allow_weight_download:=true` is given.

```bash
# start (model: default_model of config/detectors.yaml, or chosen at launch)
ros2 run spot yolo_detector.py
ros2 run spot yolo_detector.py --ros-args -p detection_model:=yolov8 -p conf_threshold:=0.4
ros2 run spot yolo_detector.py --ros-args -p detection_model:=yolov8 \
    -p yolov8_weights:=$HOME/ros_humble_spot_test/spot_ws/src/spot/models/techspark_seg_v2_best.pt

# change while running (or use rqt -> Plugins -> Configuration -> Dynamic Reconfigure)
ros2 param set /yolo_detector conf_threshold 0.4
ros2 param set /yolo_detector detection_model yolov8
ros2 param set /yolo_detector yolov7_weights /path/to/other.pt
```

**Input image.** The detector subscribes one `sensor_msgs/Image` topic,
`image_topic` in `config/detectors.yaml`. `/camera_insta` is the insta360 image stitched by
the camera driver: front fisheye in the left half, back fisheye in the right
half (2880x1440), both from the same camera frame. Images made of N views side
by side are inferred at N x the model's normal size, so each view keeps its
resolution. Only the newest image is processed (queue of 1).

**Runtime parameters**: `detection_model`, `yolov8_weights`, `yolov7_weights`
(empty = default path), `conf_threshold` (applied instantly), `publish_visualization`.
Switching model/weights loads the new model in a background thread while the old
one keeps publishing; it is swapped in only after loading succeeded. On failure
the old model keeps running and the parameters are put back. An unknown model,
or a switch requested while another one is still loading, is rejected (the
`ros2 param set` call fails with the reason). Every `ros2 param set` that
changes model or weights starts a reload: to change both, set the weights
first, then `detection_model`.

**Launch-time parameters** (read-only afterwards): `detector_device` (default
`cuda:0` if available), `allow_weight_download` (false), `topic_prefix`
(`/yolo`), `detection_stamp` (`now` or `image`), and overrides of any yaml
`options` (`sam2_checkpoint`, `sam2_config`, `sam2_bf16`).

**Configuration file** `config/detectors.yaml`: backend table
(`name -> python.module:Class`), each backend's default `weights` path
(relative paths are relative to `config/`, so `../models/best.7.10.pt` is
`<package>/models/best.7.10.pt`) and load `options` (e.g. the SAM2
checkpoint), the `detection_model` modes (which backends each one runs) and
the default model. Weights priority: weights parameter > yaml `weights` >
backend built-in default. Changes take effect the next time the node starts.
Use another file with `export SPOT_DETECTOR_CONFIG=/path/to/file.yaml`.

**Adding a backend**: subclass `spot.detection.DetectorBackend` (`load`, `infer`,
`unload`), add it under `backends:` in `config/detectors.yaml`, add a mode that
uses it under `modes:`, then rebuild (new file).

**Tests** (after `colcon build --symlink-install` and `source install/setup.bash`):
```bash
cd ~/ros_humble_spot_test/spot_ws
python3 src/spot/test/test_detection_interface.py   # no GPU/weights needed
python3 src/spot/test/test_backends.py              # compares to test/baseline/ when recorded
python3 src/spot/test/record_baseline.py --model yolov8   # record reference output
python3 src/spot/test/test_manager_ros.py           # runtime switching over ROS 2
```

---

## Published / Subscribed Topics

### spot_base.py

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Sub | `/spot/waypoint` | `PoseStamped` | Goal from autonomous planner (priority 3) |
| Sub | `/goal_pose` | `PoseStamped` | Goal from RViz2 click (priority 2) |
| Sub | `/spot/cmd_vel` | `Twist` | Velocity from teleop (priority 1) |
| Sub | `/spot/teleop_active` | `Bool` | Teleop heartbeat — suppresses lower-priority inputs |
| Sub | `/spot/sit` | `Bool` | Sit command from teleop |
| Sub | `/spot/stand` | `Bool` | Stand command from teleop |
| Sub | `/spot/body_pose` | `Twist` | Body pose from teleop (`linear.z`=height, `angular.xyz`=roll/pitch/yaw) |
| Sub | `/spot/posture` | `PoseStamped` | Body posture from the planner (world-frame quaternion; position is ignored) |
| Sub | `/spot/reset_odom` | `Bool` | `true` = reset odometry: current pose becomes the map origin (x=y=0, yaw=0) |
| Srv | `/spot/reset_odometry` | `std_srvs/Trigger` | Same reset as a service (`ros2 service call /spot/reset_odometry std_srvs/srv/Trigger`) |
| Pub | `/spot/odom` | `Odometry` | Robot odometry at 33 Hz |
| Pub | `/spot/pose` | `PoseStamped` | Robot pose at 33 Hz |
| Pub | `/tf` | | `map` → `spot_base` |
| Pub | `/spot_image` | `Image` | Spot camera feed at 10 Hz (when the camera stream is running) |
| Pub | `/spot/teleop_feedback` | `String` | Feedback messages to teleop node |

**Odometry reset.** The Spot API has no RPC to reset its odom/vision frames (their origin is fixed at
robot boot), so `spot_base.py` re-bases the vision frame in software: after a reset, `/spot/odom`,
`/spot/pose`, TF `map->spot_base` and every incoming goal are expressed relative to the body pose at
reset time (gravity-aligned: only x, y, yaw; z is kept unless `-p reset_odom_z:=true`).
`ros2 run spot spot_base.py --ros-args -p reset_odom_on_start:=true` resets once at node start.

### yolo_detector.py

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Sub | `/camera_insta` | `Image` | Input image (`image_topic` in `config/detectors.yaml`) |
| Pub | `/yolo/detection` | `Detection2DArray` | One per backend per image; `header.frame_id` = `yolov8_detections` / `yolov7_sam2_detections`, `header.stamp` = arrival time of the image (`-p detection_stamp:=image` = the image's own stamp). Each `Detection2D.id` is `"1"`, `"2"`, … unique within the image |
| Pub | `/yolo/mask` | `Image` (mono8) | Instance mask of the same image (same stamp): pixel value = `Detection2D.id` of the object, 0 = background (built only when subscribed) |
| Pub | `/yolo/visualization` | `Image` (bgr8) | Annotated image (built only when subscribed) |

### spot_teleop_keyboard.py

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Pub | `/spot/cmd_vel` | `Twist` | Velocity commands at 10 Hz while keys are held |
| Pub | `/spot/body_pose` | `Twist` | Body pose on key press |
| Pub | `/spot/teleop_active` | `Bool` | true at 10 Hz while keys are held, false on release |
| Pub | `/spot/sit` | `Bool` | Sit on `Z` |
| Pub | `/spot/stand` | `Bool` | Stand on `X` |
| Sub | `/spot/odom` | `Odometry` | Position display |
| Sub | `/spot/teleop_feedback` | `String` | Feedback display |

---

## Differences from the ROS 1 package

| | ROS 1 (Noetic) | ROS 2 (Humble) |
|---|---|---|
| Build | `catkin_make` | `colcon build --symlink-install` (ament_cmake + ament_cmake_python) |
| Run | `rosrun spot X.py _param:=v` | `ros2 run spot X.py --ros-args -p param:=v` |
| Runtime detector settings | dynamic_reconfigure (`cfg/Detector.cfg`) | node parameters (`ros2 param set /yolo_detector …`); an invalid request is rejected instead of reverted |
| RViz click goal | `/move_base_simple/goal` | `/goal_pose` |
| Object masks | one `Detection2D.source_img` per detection, `/yolo/mask` = union | `vision_msgs` 4 has no `source_img`: `/yolo/mask` is an instance image, pixel value = `Detection2D.id` |
| Detection class | `results[0].id` (int), `.score` | `results[0].hypothesis.class_id` (string), `.hypothesis.score` |
| Box centre | `bbox.center.x/y` | `bbox.center.position.x/y` |
| Config / weights location | found next to the sources | found through the package share directory (links to the sources with `--symlink-install`) |
| SAM2 | git checkout on `PYTHONPATH` | pip package `sam2`, checkpoint in `models/sam2.1_hiera_tiny.pt` |
