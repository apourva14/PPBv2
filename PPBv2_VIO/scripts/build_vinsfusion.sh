#!/usr/bin/env bash
# Build the offline VINS-Fusion bench runner (no Docker, no root):
#
#   scripts/build_vinsfusion.sh        workspace: $VINSFUSION_WS (gpu_host_env.sh sets it)
#
# Needs ROS 2 Humble in /opt/ros/humble and the system OpenCV 4, Eigen, Boost, glog, gflags,
# SuiteSparse (Ubuntu 22.04 packages), plus network for the clones (on a host with broken
# DNS, run it through the resolver wrapper, e.g. ~/ppbv2/netfix/campus-dns
# scripts/build_vinsfusion.sh).
#
# The port is written against Ceres >= 2.1 (ceres::Manifold); Ubuntu 22.04 ships 2.0, so
# Ceres 2.1.0 (the version the port names) is built first into $VINSFUSION_WS/ceres
# (static, used only by this workspace).
#
# Then builds these packages into $VINSFUSION_WS/install:
#   camera_models          from the VINS-Fusion ROS 2 port (zinuok/VINS-Fusion-ROS2, GPL-3.0)
#   mcap_vendor, rosbag2_storage_mcap (+ the two small packages it declares for its tests)
#                          ros2/rosbag2 at the installed Humble rosbag2 version: the /vio/*
#                          bags are MCAP and this host's ROS has only the sqlite3 plugin
#   ppb_vio_vinsfusion     our runner; compiles the port's estimator sources (VINS_FUSION_ROOT)
# The port builds unmodified with the CPU feature tracker (its GPU_MODE is off at this
# commit). Build-compatibility patches, if ever needed, go in docker/vinsfusion/*.patch;
# they are applied to the port checkout and must not change the estimator's behaviour.
set -euo pipefail

VINS_URL=https://github.com/zinuok/VINS-Fusion-ROS2.git
VINS_COMMIT=72023bc5d2abb14faa4c02a5c040d84f996b587a
ROSBAG2_URL=https://github.com/ros2/rosbag2.git
CERES_URL=https://github.com/ceres-solver/ceres-solver.git
CERES_TAG=2.1.0

REPO=$(cd "$(dirname "$0")/.." && pwd)
WS=${VINSFUSION_WS:-/opt/vio/vinsfusion_ws}
JOBS=${JOBS:-4}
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
checkout "$VINS_URL" "$WS/src/VINS-Fusion-ROS2" "$VINS_COMMIT"
[ "$(git -C "$WS/src/VINS-Fusion-ROS2" rev-parse HEAD)" = "$VINS_COMMIT" ] \
  || { echo "VINS-Fusion checkout is not at $VINS_COMMIT" >&2; exit 1; }
checkout "$ROSBAG2_URL" "$WS/src/rosbag2" "$ROSBAG2_TAG"

for patch in "$REPO"/docker/vinsfusion/*.patch; do
  [ -f "$patch" ] || continue
  if git -C "$WS/src/VINS-Fusion-ROS2" apply --reverse --check "$patch" 2>/dev/null; then
    continue  # already applied
  fi
  git -C "$WS/src/VINS-Fusion-ROS2" apply "$patch"
  echo "applied $(basename "$patch")"
done
ln -sfn "$REPO/src/ppb_vio_vinsfusion" "$WS/src/ppb_vio_vinsfusion"

if [ ! -f "$WS/ceres/lib/cmake/Ceres/CeresConfig.cmake" ]; then
  checkout "$CERES_URL" "$WS/ceres-src" "$CERES_TAG"
  cmake -S "$WS/ceres-src" -B "$WS/ceres-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$WS/ceres" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
    -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  cmake --build "$WS/ceres-build" -j "$JOBS"
  cmake --install "$WS/ceres-build"
fi

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u
cd "$WS"
MAKEFLAGS=-j$JOBS colcon build \
  --packages-select mcap_vendor rosbag2_storage_mcap_testdata rosbag2_test_common \
    rosbag2_storage_mcap camera_models ppb_vio_vinsfusion \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    "-DVINS_FUSION_ROOT=$WS/src/VINS-Fusion-ROS2" "-DCeres_DIR=$WS/ceres/lib/cmake/Ceres"

{
  echo "vinsfusion_port: $VINS_URL $VINS_COMMIT"
  echo "vinsfusion_patches: $(cd "$REPO/docker/vinsfusion" 2>/dev/null && ls -- *.patch 2>/dev/null | tr '\n' ' ')"
  echo "rosbag2_storage_mcap: $ROSBAG2_URL $ROSBAG2_TAG"
  echo "ceres: $CERES_URL $CERES_TAG (static, $WS/ceres)"
} > "$WS/VERSIONS"
echo "built $WS/install (source scripts/vio_env.sh vinsfusion)"
