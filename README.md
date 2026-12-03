# Spot ROS1 Package

ROS Noetic driver and control stack for the Boston Dynamics Spot robot.

---

## Table of Contents
- [Environment Setup](#environment-setup)
- [Connect to Spot](#connect-to-spot)
- [Control Modes and Priority](#control-modes-and-priority)
- [Running Nodes](#running-nodes)
- [Keyboard Teleop Controls](#keyboard-teleop-controls)
- [Object Detection](#object-detection)
- [Published / Subscribed Topics](#published--subscribed-topics)

---

## Environment Setup

Add to `~/.bashrc`:
```bash
export BOSDYN_CLIENT_USERNAME=user
export BOSDYN_CLIENT_PASSWORD=scgau6g5w987
export SPOT_HOSTNAME="192.168.80.3"   # adjust per connection method below
```

Install dependencies:
```bash
mkdir -p spot_ws/src
cd spot_ws/src
git clone https://github.com/LibraJoy/spot.git
cd spot/src/spot
pip install -r requirements.txt
pip install pynput          # required for keyboard teleop
cd ~/spot_ws
catkin_make
```

---

## Connect to Spot

| Method | IP Address |
|--------|-----------|
| Ethernet via Spot Dock | `192.168.50.3` |
| Ethernet via rear connector | `10.0.0.3` |
| Spot Wi-Fi | `192.168.80.3` |

To switch connection method:
```bash
# In ~/.bashrc
export SPOT_HOSTNAME="<IP ADDRESS>"

# In spot_ws/src/spot/src/spot/estop_nogui.py
argv.append("<IP ADDRESS>")
```

**Always start the E-Stop before any other node:**
```bash
cd ~/spot_ws/src/spot/src/spot
python estop_nogui.py
```

---

## Control Modes and Priority

Three control modes are supported. **Priority is fixed** — higher modes override lower ones while active:

| Priority | Mode | Trigger | Description |
|----------|------|---------|-------------|
| **1 (Highest)** | Keyboard Teleop | `spot_teleop_keyboard.py` running | Direct velocity commands; overrides all other inputs while the node is alive |
| **2** | RViz Click | `2D Nav Goal` in RViz → `/move_base_simple/goal` | Single-goal trajectory commands |
| **3 (Lowest)** | Autonomous Planner | `autonomous_robot` package → `/spot/waypoint` | Exploration and navigation goals |

**How the override works:** `spot_teleop_keyboard.py` publishes a 1 Hz heartbeat on `/spot/teleop_active`. While the heartbeat is fresh (< 2 s old), `spot_base.py` silently drops all incoming `/spot/waypoint` and `/move_base_simple/goal` messages. When the teleop node exits, autonomous control resumes automatically after ~2 s.

**Use teleop for:**
- Emergency stops during autonomous runs
- Manual positioning for LiDAR-camera calibration or SlideSLAM initialization
- Operations where autonomous planning is not desired

---

## Running Nodes

### Core

```bash
# Terminal 1 — E-Stop (always first)
cd ~/spot_ws/src/spot/src/spot && python estop_nogui.py

# Terminal 2 — Main driver (odometry, waypoint control)
rosrun spot spot_base.py

# Detector (own node, see "Object Detection")
rosrun spot yolo_detector.py

# Terminal 3 — Camera image publisher
rosrun spot img_pub.py

# Terminal 4 — Pose and odometry republisher
rosrun spot publisher.py
```

### Keyboard Teleop (highest priority)

```bash
# In a new terminal — teleop immediately overrides planner and RViz
rosrun spot spot_teleop_keyboard.py
```

Close the teleop terminal (or press ESC) to hand control back to the planner / RViz.

---

## Keyboard Teleop Controls

The teleop node uses `termios`/stdin so it works over **SSH without X11**.

| Key | Action |
|-----|--------|
| `W` / `S` | Forward / Backward |
| `A` / `D` | Strafe Left / Right |
| `Q` / `E` | Rotate Left / Right |
| `R` / `F` | Increase / Decrease body height (limit ±10 cm) |
| `↑` / `↓` | Pitch forward / backward |
| `←` / `→` | Roll left / right |
| `,` / `.` | Body yaw left / right (limit ±25°) |
| `H` | Reset body pose to default |
| `Z` | Sit |
| `X` | Stand |
| `Space` | Emergency stop (zero all velocity) |
| `+` / `-` | Increase / Decrease speed |
| `ESC` or `Ctrl+C` | Exit teleop (returns control to planner/RViz) |

**Multi-key movement:** W+Q, A+E, etc. are combinable — each movement key tracks its own hold timestamp (250 ms expiry). Terminal key-repeat keeps it active while held; releasing a key causes it to expire within ~250 ms.

Body pose keys are incremental per press and are not affected by the hold timeout.

Default speed: **0.3 m/s linear**, **0.2 rad/s angular**. Range: 0.1 – 1.5 m/s.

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

Weights are not in the repo: put them in `models/` (or point the weights
parameters at another path). Missing weights are reported and the node keeps
running; nothing is downloaded unless `_allow_weight_download:=true` is given.

```bash
# start (model: default_model of config/detectors.yaml, or chosen at launch)
rosrun spot yolo_detector.py
rosrun spot yolo_detector.py _detection_model:=yolov8 _conf_threshold:=0.4

# change while running (GUI, or command line)
rosrun rqt_reconfigure rqt_reconfigure
rosrun dynamic_reconfigure dynparam set /<detector node> detection_model yolov8
rosrun dynamic_reconfigure dynparam set /<detector node> yolov7_weights /root/spot_ws/src/spot/models/other.pt
```

**Input image.** The detector subscribes one `sensor_msgs/Image` topic,
`image_topic` in `config/detectors.yaml`. `/camera_insta` is the insta360 image stitched by
the camera driver: front fisheye in the left half, back fisheye in the right
half (2880x1440), both from the same camera frame — detections are in the
combined-image coordinates `map_manager` expects for `omnidir_dual`. Images
made of N views side by side are inferred at N x the model's normal size, so
each view keeps its resolution.

**Runtime parameters** (`cfg/Detector.cfg`): `detection_model`, `yolov8_weights`,
`yolov7_weights` (empty = default path), `conf_threshold` (applied instantly),
`publish_visualization`.
Switching model/weights loads the new model in a background thread while the old
one keeps publishing; it is swapped in only after loading succeeded. On failure
the old model keeps running and the parameters are reverted. A switch requested
while another one is still loading is rejected (try again when it finishes).

**Launch-time parameters**: `~detector_device` (default `cuda:0` if available),
`~allow_weight_download` (false), and overrides of any yaml `options`
(`~sam2_checkpoint`, `~sam2_config`, `~sam2_bf16`; bf16 is off by default
because the old node effectively ran SAM2 in fp32).

**Configuration file** `config/detectors.yaml`: backend table
(`name -> python.module:Class`), each backend's default `weights` path
(relative paths are relative to `config/`, so `../models/best.7.10.pt` is
`<package>/models/best.7.10.pt`) and load `options` (e.g. the SAM2
checkpoint), the `detection_model` modes (which backends each one runs) and
the default model. Weights priority: runtime weights parameter (rqt / dynparam
/ rosparam) > yaml `weights` > backend built-in default. A rosparam with the
same name as a yaml option overrides it (e.g. `_sam2_bf16:=true`). The
rqt_reconfigure dropdown and weights fields are generated from it at build
time, so after editing it run `touch src/spot/cfg/Detector.cfg && catkin_make`.
Use another file with `export SPOT_DETECTOR_CONFIG=/path/to/file.yaml`.

**Adding a backend**: subclass `spot.detection.DetectorBackend` (`load`, `infer`,
`unload`), add it under `backends:` in `config/detectors.yaml`, add a mode that
uses it under `modes:`, then rebuild.

**Tests** (inside the container, after `catkin_make`):
```bash
source /root/spot_ws/devel/setup.bash && cd /
python3 /root/spot_ws/src/spot/test/test_detection_interface.py   # no GPU/weights needed
python3 /root/spot_ws/src/spot/test/test_backends.py              # compares to test/baseline/ when weights exist
python3 /root/spot_ws/src/spot/test/record_baseline.py --model yolov8   # record reference output
export ROS_MASTER_URI=http://localhost:11391 && (roscore -p 11391 &) && sleep 3
python3 /root/spot_ws/src/spot/test/test_manager_ros.py           # runtime switching over ROS
```

---

## Published / Subscribed Topics

### spot_base.py

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Sub | `/spot/waypoint` | `PoseStamped` | Goal from autonomous planner (priority 3) |
| Sub | `/move_base_simple/goal` | `PoseStamped` | Goal from RViz click (priority 2) |
| Sub | `/spot/cmd_vel` | `Twist` | Velocity from teleop (priority 1) |
| Sub | `/spot/teleop_active` | `Bool` | Teleop heartbeat — suppresses lower-priority inputs |
| Sub | `/spot/sit` | `Bool` | Sit command from teleop |
| Sub | `/spot/stand` | `Bool` | Stand command from teleop |
| Sub | `/spot/body_pose` | `Twist` | Body pose from teleop (`linear.z`=height, `angular.xyz`=roll/pitch/yaw) |
| Sub | `/spot/reset_odom` | `Bool` | `true` = reset odometry: current pose becomes the map origin (x=y=0, yaw=0) |
| Srv | `/spot/reset_odometry` | `std_srvs/Trigger` | Same reset as a service (`rosservice call /spot/reset_odometry`) |
| Pub | `/spot/odom` | `Odometry` | Robot odometry at 33 Hz |
| Pub | `/spot/pose` | `PoseStamped` | Robot pose at 33 Hz |
| Pub | `/spot_image` | `Image` | Camera feed at 10 Hz |
| Pub | `/spot/teleop_feedback` | `String` | Feedback messages to teleop node |

### yolo_detector.py

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Sub | `/camera_insta` | `Image` | Input image (`image_topic` in `config/detectors.yaml`) |
| Pub | `/yolo/detection` | `Detection2DArray` | One per backend per image; `header.frame_id` = `yolov8_detections` / `yolov7_sam2_detections`, `header.stamp` = arrival time of the image (`_detection_stamp:=image` = the image's own stamp); per-object mask in `source_img` |
| Pub | `/yolo/mask` | `Image` (mono8) | Union of all object masks |
| Pub | `/yolo/visualization` | `Image` (bgr8) | Annotated image (built only when subscribed) |

**Odometry reset.** The Spot API has no RPC to reset its odom/vision frames (their origin is fixed at
robot boot), so `spot_base.py` re-bases the vision frame in software: after a reset, `/spot/odom`,
`/spot/pose`, TF `map->spot_base` and every incoming goal are expressed relative to the body pose at
reset time (gravity-aligned: only x, y, yaw; z is kept unless `_reset_odom_z:=true`).
`rosrun spot spot_base.py _reset_odom_on_start:=true` resets once at node start. Do the reset BEFORE
starting the ouster LiDAR mapping stack (it aligns its map to `/spot/odom` only during its init window),
or restart the LiDAR stack after a reset; the planner's occupancy map must also be restarted.

### spot_teleop_keyboard.py

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Pub | `/spot/cmd_vel` | `Twist` | Velocity commands at 10 Hz |
| Pub | `/spot/body_pose` | `Twist` | Body pose on key press |
| Pub | `/spot/teleop_active` | `Bool` | Heartbeat at 1 Hz |
| Pub | `/spot/sit` | `Bool` | Sit on `Z` |
| Pub | `/spot/stand` | `Bool` | Stand on `X` |
| Sub | `/spot/odom` | `Odometry` | Position display |
| Sub | `/spot/teleop_feedback` | `String` | Feedback display |
