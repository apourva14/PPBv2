# Source (do not execute) to set up a shell for one estimator:
#     source /ppbv2_vio/scripts/vio_env.sh openvins
#
# Each VIO frontend has its own workspace (docker/Dockerfile); never overlay two
# in one shell.

_vio_estimator="${1:-}"
case "$_vio_estimator" in
  openvins) _vio_ws=/opt/vio/openvins_ws/install ;;
  # MAC-VO is plain Python in its own virtualenv (/opt/macvo-venv, docker/Dockerfile.gpu);
  # its offline bench uses no ROS workspace.
  macvo) _vio_ws="" ;;
  # VINS-Fusion runner + its deps (camera_models, rosbag2 MCAP storage):
  # scripts/build_vinsfusion.sh.
  vinsfusion) _vio_ws="${VINSFUSION_WS:-/opt/vio/vinsfusion_ws}/install" ;;
  # ORB-SLAM3 runner + rosbag2 MCAP storage: scripts/build_orbslam3.sh.
  orbslam3) _vio_ws="${ORBSLAM3_WS:-/opt/vio/orbslam3_ws}/install" ;;
  *)
    echo "usage: source vio_env.sh <openvins|macvo|vinsfusion|orbslam3>" >&2
    return 2 2>/dev/null || exit 2 ;;
esac

if [ -n "${PPB_VIO_ESTIMATOR:-}" ] && [ "$PPB_VIO_ESTIMATOR" != "$_vio_estimator" ]; then
  echo "this shell is already set up for $PPB_VIO_ESTIMATOR; open a new shell for $_vio_estimator" >&2
  return 1 2>/dev/null || exit 1
fi

# setup.bash scripts reference unset variables; do not run them under `set -u`.
_vio_had_u=0; case $- in *u*) _vio_had_u=1; set +u ;; esac
if [ -n "$_vio_ws" ]; then
source /opt/ros/humble/setup.bash
source "$_vio_ws/setup.bash"
# The vinsfusion and orbslam3 benches need only their own workspace (config generation and
# the adapter run on the tools Python), so they also work on a host without the ppb_vio build.
if [ "$_vio_estimator" != vinsfusion ] && [ "$_vio_estimator" != orbslam3 ]; then
# Fusion layer (robot_localization); independent of the frontend workspace.
[ -f /opt/vio/localization_ws/install/setup.bash ] && source /opt/vio/localization_ws/install/setup.bash
if [ -f /ppb_ws/install/setup.bash ]; then
  source /ppb_ws/install/setup.bash
else
  echo "warning: ppb_vio is not built yet; run /ppbv2_vio/scripts/build_ppb_vio.sh" >&2
fi
fi
# Offline bench runner for this frontend (e.g. /ppb_ws/install_openvins).
if [ -f "/ppb_ws/install_$_vio_estimator/setup.bash" ]; then
  source "/ppb_ws/install_$_vio_estimator/setup.bash"
fi
fi
[ "$_vio_had_u" = 1 ] && set -u

export PPB_VIO_ESTIMATOR="$_vio_estimator"
unset _vio_estimator _vio_ws _vio_had_u
