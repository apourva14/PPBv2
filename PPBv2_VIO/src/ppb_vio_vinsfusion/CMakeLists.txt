cmake_minimum_required(VERSION 3.8)
project(ppb_vio_vinsfusion)

# Offline VINS-Fusion runner (scripts/build_vinsfusion.sh). The estimator is compiled
# here from the pinned VINS-Fusion ROS 2 port's source tree (VINS_FUSION_ROOT): the port
# builds it as a library it does not install, and camera_models installs no headers.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(VINS_FUSION_ROOT "" CACHE PATH "checkout of the pinned VINS-Fusion ROS 2 port")
set(VINS_SRC ${VINS_FUSION_ROOT}/vins/src)
if(NOT EXISTS ${VINS_SRC}/estimator/estimator.cpp)
  message(FATAL_ERROR "VINS_FUSION_ROOT=${VINS_FUSION_ROOT} is not a VINS-Fusion ROS 2 checkout")
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcpputils REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(camera_models REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)

set(VINS_DEPS rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros
    cv_bridge image_transport camera_models)

# Same source list as the port's vins_lib (vins/CMakeLists.txt).
add_library(vins_core STATIC
  ${VINS_SRC}/estimator/parameters.cpp
  ${VINS_SRC}/estimator/estimator.cpp
  ${VINS_SRC}/estimator/feature_manager.cpp
  ${VINS_SRC}/factor/pose_local_parameterization.cpp
  ${VINS_SRC}/factor/projectionTwoFrameOneCamFactor.cpp
  ${VINS_SRC}/factor/projectionTwoFrameTwoCamFactor.cpp
  ${VINS_SRC}/factor/projectionOneFrameTwoCamFactor.cpp
  ${VINS_SRC}/factor/marginalization_factor.cpp
  ${VINS_SRC}/utility/utility.cpp
  ${VINS_SRC}/utility/visualization.cpp
  ${VINS_SRC}/utility/CameraPoseVisualization.cpp
  ${VINS_SRC}/initial/solve_5pts.cpp
  ${VINS_SRC}/initial/initial_aligment.cpp
  ${VINS_SRC}/initial/initial_sfm.cpp
  ${VINS_SRC}/initial/initial_ex_rotation.cpp
  ${VINS_SRC}/featureTracker/feature_tracker.cpp)
target_include_directories(vins_core PUBLIC ${VINS_SRC} ${VINS_FUSION_ROOT}/camera_models/include
                           ${EIGEN3_INCLUDE_DIR} ${CERES_INCLUDE_DIRS})
target_link_libraries(vins_core ${OpenCV_LIBS} ${CERES_LIBRARIES})
ament_target_dependencies(vins_core ${VINS_DEPS})

add_executable(vinsfusion_serial src/vinsfusion_serial.cpp)
target_link_libraries(vinsfusion_serial vins_core)
ament_target_dependencies(vinsfusion_serial ${VINS_DEPS} rosbag2_cpp rosbag2_storage sensor_msgs)
install(TARGETS vinsfusion_serial DESTINATION lib/${PROJECT_NAME})

ament_package()
