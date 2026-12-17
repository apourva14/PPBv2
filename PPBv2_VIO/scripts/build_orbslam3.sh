#!/usr/bin/env bash
# Build the offline ORB-SLAM3 (stereo-inertial) bench runner (no Docker, no root):
#
#   scripts/build_orbslam3.sh        workspace: $ORBSLAM3_WS (gpu_host_env.sh sets it)
#
# Needs ROS 2 Humble in /opt/ros/humble and the Ubuntu 22.04 packages OpenCV 4, Eigen 3,
# Boost (serialization), OpenSSL, GLEW and OpenGL headers, plus network for the clones (on
# a host with broken DNS, run it through the resolver wrapper, e.g.
# ~/ppbv2/netfix/campus-dns scripts/build_orbslam3.sh).
#
# Builds, all inside $ORBSLAM3_WS:
#   pangolin/              Pangolin v0.6 (ORB-SLAM3 links it even with the viewer off;
#                          v0.6 is the C++11 release ORB-SLAM3 was written against)
#   src/ORB_SLAM3          UZ-SLAMLab/ORB_SLAM3 at a pinned commit (GPL-3.0): Thirdparty
#                          DBoW2 + g2o, libORB_SLAM3.so (the library only, no examples),
#                          and the ORB vocabulary unpacked
#   install/               colcon: mcap_vendor + rosbag2_storage_mcap (the /vio/* bags are
#                          MCAP and this host's ROS has only sqlite3) and ppb_vio_orbslam3,
#                          our runner, linked against the library above
# docker/orbslam3/*.patch are applied to the checkout. They must not change the algorithm:
#   0001  read-only accessors, so the runner can read the current frame's IMU state and
#         the active map's inertial-initialization stage
#   0002  compile ORB-SLAM3 as C++17 instead of C++11. Its bundled g2o (and DBoW2, and the
#         runner) build as GCC 11's default C++17, where Eigen 3.4 drops its aligned
#         operator new; with ORB-SLAM3 at C++11 a g2o vertex allocated by ORB-SLAM3 is
#         freed by g2o through the other allocator ("double free or corruption" in the
#         first PoseOptimization). C++17 forbids ++ on a bool: LoopClosing's three
#         mnFullBAIdx++ become the equivalent mnFullBAIdx = true.
set -euo pipefail

ORB_URL=https://github.com/UZ-SLAMLab/ORB_SLAM3.git
ORB_COMMIT=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4   # master, 2022-02-10 (V1.0 + docs)
PANGOLIN_URL=https://github.com/stevenlovegrove/Pangolin.git
PANGOLIN_TAG=v0.6
ROSBAG2_URL=https://github.com/ros2/rosbag2.git

REPO=$(cd "$(dirname "$0")/.." && pwd)
WS=${ORBSLAM3_WS:-/opt/vio/orbslam3_ws}
JOBS=${JOBS:-4}
# The OpenCV that ROS' cv_bridge links (Ubuntu's 4.5): a host may also have another one in
# /usr/local, which CMake would find first; one process must not load two.
OPENCV_DIR=${OPENCV_DIR:-/usr/lib/x86_64-linux-gnu/cmake/opencv4}
[ -f /opt/ros/humble/setup.bash ] || { echo "ROS 2 Humble not found in /opt/ros/humble" >&2; exit 1; }
# rosbag2 storage plugin must match the installed rosbag2 exactly (same ABI).
ROSBAG2_TAG=${ROSBAG2_TAG:-$(sed -n 's:.*<version>\(.*\)</version>.*:\1:p' \
  /opt/ros/humble/share/rosbag2_cpp/package.xml)}

checkout() {  # url dir ref
  if [ ! -d "$2/.git" ]; then
    git clone --quiet "$1" "$2"
  fi
  git -C "$2" -c advice.detachedHead=false checkout --quiet "$3"
}

mkdir -p "$WS/src"
ORB=$WS/src/ORB_SLAM3
checkout "$ORB_URL" "$ORB" "$ORB_COMMIT"
[ "$(git -C "$ORB" rev-parse HEAD)" = "$ORB_COMMIT" ] \
  || { echo "ORB_SLAM3 checkout is not at $ORB_COMMIT" >&2; exit 1; }
checkout "$ROSBAG2_URL" "$WS/src/rosbag2" "$ROSBAG2_TAG"

for patch in "$REPO"/docker/orbslam3/*.patch; do
  [ -f "$patch" ] || continue
  if git -C "$ORB" apply --reverse --check "$patch" 2>/dev/null; then
    continue  # already applied
  fi
  git -C "$ORB" apply "$patch"
  echo "applied $(basename "$patch")"
done
ln -sfn "$REPO/src/ppb_vio_orbslam3" "$WS/src/ppb_vio_orbslam3"

# Pangolin v0.6, core only (no video/ffmpeg, no Python, no examples).
if [ ! -f "$WS/pangolin/lib/cmake/Pangolin/PangolinConfig.cmake" ]; then
  checkout "$PANGOLIN_URL" "$WS/pangolin-src" "$PANGOLIN_TAG"
  cmake -S "$WS/pangolin-src" -B "$WS/pangolin-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$WS/pangolin" -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF \
    -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_VIDEO=OFF \
    -DBUILD_PANGOLIN_FFMPEG=OFF -DBUILD_PANGOLIN_LIBREALSENSE=OFF \
    -DBUILD_PANGOLIN_LIBREALSENSE2=OFF -DBUILD_PANGOLIN_OPENNI2=OFF \
    -DBUILD_PANGOLIN_DEPTHSENSE=OFF -DBUILD_PANGOLIN_ZSTD=OFF -DBUILD_PANGOLIN_LZ4=OFF
  cmake --build "$WS/pangolin-build" -j "$JOBS"
  cmake --install "$WS/pangolin-build"
fi

# ORB-SLAM3 third-party libraries, then the library itself (same steps as its build.sh,
# without the examples).
for lib in DBoW2 g2o; do
  cmake -S "$ORB/Thirdparty/$lib" -B "$ORB/Thirdparty/$lib/build" -DCMAKE_BUILD_TYPE=Release \
    "-DOpenCV_DIR=$OPENCV_DIR"
  cmake --build "$ORB/Thirdparty/$lib/build" -j "$JOBS"
done
if [ ! -f "$ORB/Vocabulary/ORBvoc.txt" ]; then
  tar --no-same-owner -xzf "$ORB/Vocabulary/ORBvoc.txt.tar.gz" -C "$ORB/Vocabulary"
fi
cmake -S "$ORB" -B "$ORB/build" -DCMAKE_BUILD_TYPE=Release "-DOpenCV_DIR=$OPENCV_DIR" \
  "-DPangolin_DIR=$WS/pangolin/lib/cmake/Pangolin"
cmake --build "$ORB/build" --target ORB_SLAM3 -j "$JOBS"

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u
cd "$WS"
MAKEFLAGS=-j$JOBS colcon build \
  --packages-select mcap_vendor rosbag2_storage_mcap_testdata rosbag2_test_common \
    rosbag2_storage_mcap ppb_vio_orbslam3 \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    "-DORB_SLAM3_ROOT=$ORB" "-DPangolin_DIR=$WS/pangolin/lib/cmake/Pangolin" \
    "-DOpenCV_DIR=$OPENCV_DIR"

{
  echo "orbslam3: $ORB_URL $ORB_COMMIT"
  echo "orbslam3_patches: $(cd "$REPO/docker/orbslam3" && ls -- *.patch | tr '\n' ' ')"
  echo "pangolin: $PANGOLIN_URL $PANGOLIN_TAG ($WS/pangolin)"
  echo "opencv: $OPENCV_DIR"
  echo "rosbag2_storage_mcap: $ROSBAG2_URL $ROSBAG2_TAG"
} > "$WS/VERSIONS"
echo "built $WS/install (source scripts/vio_env.sh orbslam3)"
