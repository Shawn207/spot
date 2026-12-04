cmake_minimum_required(VERSION 3.8)
project(spot)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# python package "spot" (src/spot) -> import spot.spot_spot, spot.detection...
ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})

# nodes: ros2 run spot <name>.py
install(PROGRAMS
  scripts/spot_base.py
  scripts/spot_teleop_keyboard.py
  scripts/yolo_detector.py
  DESTINATION lib/${PROJECT_NAME}
)

# config/detectors.yaml and the weights it points to (../models) are read from
# the share directory; build with --symlink-install so they are links to here
install(DIRECTORY config models
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
