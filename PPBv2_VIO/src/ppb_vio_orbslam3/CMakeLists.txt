cmake_minimum_required(VERSION 3.8)
project(ppb_vio_orbslam3)

# Offline ORB-SLAM3 runner (scripts/build_orbslam3.sh). Links libORB_SLAM3.so and its
# Thirdparty DBoW2/g2o from the pinned checkout (ORB_SLAM3_ROOT), built there by the
# script; ORB-SLAM3 installs nothing.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# ORB-SLAM3 is compiled with -march=native; Eigen's member alignment in its classes
# (Frame, KeyFrame, ...) depends on it, so this code must use the same flag.
add_compile_options(-march=native -O3)

set(ORB_SLAM3_ROOT "" CACHE PATH "checkout of the pinned ORB_SLAM3, built by build_orbslam3.sh")
if(NOT EXISTS ${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so)
  message(FATAL_ERROR "ORB_SLAM3_ROOT=${ORB_SLAM3_ROOT} has no lib/libORB_SLAM3.so")
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Pangolin REQUIRED)

add_executable(orbslam3_serial src/orbslam3_serial.cpp)
target_include_directories(orbslam3_serial PRIVATE
  ${ORB_SLAM3_ROOT} ${ORB_SLAM3_ROOT}/include ${ORB_SLAM3_ROOT}/include/CameraModels
  ${ORB_SLAM3_ROOT}/Thirdparty/Sophus ${EIGEN3_INCLUDE_DIR} ${Pangolin_INCLUDE_DIRS})
target_link_libraries(orbslam3_serial
  ${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so
  ${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib/libDBoW2.so
  ${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib/libg2o.so
  ${OpenCV_LIBS} ${Pangolin_LIBRARIES} -lboost_serialization -lcrypto)
ament_target_dependencies(orbslam3_serial rclcpp rosbag2_cpp rosbag2_storage sensor_msgs
  nav_msgs cv_bridge)
# The libraries stay in the checkout (and Pangolin in the workspace): keep their paths.
set_target_properties(orbslam3_serial PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS orbslam3_serial DESTINATION lib/${PROJECT_NAME})

ament_package()
