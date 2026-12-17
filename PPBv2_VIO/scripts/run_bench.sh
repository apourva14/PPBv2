#!/usr/bin/env bash
# Offline (serial) VIO bench run: the frontend reads the bag directly, so no
# message can be dropped and a run is repeatable on any machine (8 GB laptop
# included). Use run_replay.sh for live end-to-end checks of the ROS nodes.
#
#   /ppbv2_vio/scripts/run_bench.sh <openvins|macvo|vinsfusion|orbslam3> <euroc|rosario_v1|ppbv2> <SEQUENCE> \
#       [--profile NAME|PATH] [--bag PATH] [--tag TAG] [--acceptance FILE|none]
#
#   --profile  estimator profile (default <frontend>_<dataset>), e.g. a tuning variant
#   --bag      input bag instead of /data/<dataset>/<SEQUENCE>/ros2_bag (stress bags)
#   --tag      suffix for the run folder name
#
# macvo needs the GPU image (docker/compose.gpu.yaml) and the weights
# (scripts/fetch_macvo_models.sh); openvins runs in the laptop/Orin image; vinsfusion
# needs its workspace (scripts/build_vinsfusion.sh, VINSFUSION_WS), orbslam3 likewise
# (scripts/build_orbslam3.sh, ORBSLAM3_WS).
# Outside a container, point the paths at a host install (scripts/gpu_host_env.sh):
#   VIO_REPO VIO_DATA VIO_TOOLS_PYTHON VIO_VERSIONS MACVO_PYTHON MACVO_ROOT
#
# Writes /data/runs/<UTC time>_bench_<frontend>_<SEQUENCE>[_TAG]/ with the exact
# estimator config, estimator output + timing, /vio/odom + /vio/status (record/),
# estimate.tum, evaluation.json, summary.txt. Exit: 0 pass, 1 fail, 2 usage.
set -euo pipefail

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 3 ] || usage
FRONTEND=$1; DATASET=$2; SEQUENCE=$3; shift 3
PROFILE=""; BAG=""; TAG=""; ACCEPTANCE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE=$2; shift 2 ;;
    --bag) BAG=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --acceptance) ACCEPTANCE=$2; shift 2 ;;
    *) usage ;;
  esac
done

# Container layout by default; a host install overrides these (scripts/gpu_host_env.sh).
REPO=${VIO_REPO:-/ppbv2_vio}
DATA=${VIO_DATA:-/data}
TOOLS_PY=("${VIO_TOOLS_PYTHON:-/opt/vio-tools/bin/python}" -I)
ACCEPTANCE=${ACCEPTANCE:-$REPO/tools/acceptance.yaml}
DS_DIR=$DATA/$DATASET/$SEQUENCE
BAG=${BAG:-$DS_DIR/ros2_bag}
PROFILE=${PROFILE:-${FRONTEND}_${DATASET}}
[ -d "$BAG" ] || { echo "missing $BAG (run the dataset loader first)" >&2; exit 1; }
[ -f "$DS_DIR/dataset.yaml" ] || { echo "missing $DS_DIR/dataset.yaml (dataset loader)" >&2; exit 1; }
PLATFORM=$DS_DIR/platform.yaml
[ -f "$PLATFORM" ] || PLATFORM=$REPO/src/ppb_vio/config/platforms/$DATASET.yaml
CALIB_ARGS=()
[ -d "$DS_DIR/$FRONTEND" ] && CALIB_ARGS=(--calibration-dir "$DS_DIR/$FRONTEND")

RUN_DIR=$DATA/runs/$(date -u +%Y%m%dT%H%M%SZ)_bench_${FRONTEND}_${SEQUENCE}${TAG:+_$TAG}
mkdir -p "$RUN_DIR/estimator"
source "$REPO/scripts/vio_env.sh" "$FRONTEND"
{
  echo "mode: offline_bench"
  echo "frontend: $FRONTEND"
  echo "dataset: $DATASET"
  echo "sequence: $SEQUENCE"
  echo "profile: $PROFILE"
  echo "input_bag: $BAG"
  echo "platform: $PLATFORM"
  echo "repo_commit: $(git -c safe.directory='*' -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "repo_dirty: $(git -c safe.directory='*' -C "$REPO" status --porcelain 2>/dev/null | grep -q . && echo true || echo false)"
  sed 's/^/upstream: /' "${VIO_VERSIONS:-/opt/vio/VERSIONS}"
  if [ "$FRONTEND" = vinsfusion ]; then
    sed 's/^/upstream: /' "${VINSFUSION_WS:-/opt/vio/vinsfusion_ws}/VERSIONS" 2>/dev/null || true
  fi
  if [ "$FRONTEND" = orbslam3 ]; then
    sed 's/^/upstream: /' "${ORBSLAM3_WS:-/opt/vio/orbslam3_ws}/VERSIONS" 2>/dev/null || true
  fi
} > "$RUN_DIR/run_info.yaml"
echo "== run directory: $RUN_DIR"

echo "== $FRONTEND (serial) on $(basename "$(dirname "$BAG")")/$(basename "$BAG")"
case "$FRONTEND" in
  openvins)
    ENTRY=$(ros2 run ppb_vio prepare_estimator_config --profile "$PROFILE" --run-dir "$RUN_DIR" "${CALIB_ARGS[@]}")
    set +e
    ros2 run ppb_vio_openvins openvins_serial "$ENTRY" "$BAG" "$RUN_DIR/estimator" \
      > "$RUN_DIR/estimator.log" 2>&1
    rc=$?
    set -e
    ;;
  macvo)
    # Plain Python in the GPU image, no ROS. The rig calibration is the Kalibr-derived
    # file the dataset loader / kalibr_to_openvins.py wrote (<dataset>/openvins/).
    PROFILE_FILE=$PROFILE
    [ -f "$PROFILE_FILE" ] || PROFILE_FILE=$REPO/src/ppb_vio/config/estimators/$PROFILE.yaml
    [ -f "$PROFILE_FILE" ] || { echo "estimator profile not found: $PROFILE" >&2; exit 1; }
    cp "$PROFILE_FILE" "$RUN_DIR/profile.yaml"
    set +e
    "${MACVO_PYTHON:-/opt/macvo-venv/bin/python}" "$REPO/tools/macvo_serial.py" \
      --profile "$RUN_DIR/profile.yaml" --bag "$BAG" --calibration-dir "$DS_DIR/openvins" \
      --platform "$PLATFORM" --run-dir "$RUN_DIR" ${MACVO_MAX_FRAMES:+--max-frames "$MACVO_MAX_FRAMES"} \
      > "$RUN_DIR/estimator.log" 2>&1
    rc=$?
    set -e
    ;;
  vinsfusion)
    # VINS-Fusion config generated from the same Kalibr rig (<dataset>/openvins/).
    PROFILE_FILE=$PROFILE
    [ -f "$PROFILE_FILE" ] || PROFILE_FILE=$REPO/src/ppb_vio/config/estimators/$PROFILE.yaml
    [ -f "$PROFILE_FILE" ] || { echo "estimator profile not found: $PROFILE" >&2; exit 1; }
    cp "$PROFILE_FILE" "$RUN_DIR/profile.yaml"
    ENTRY=$("${TOOLS_PY[@]}" "$REPO/tools/vinsfusion_config.py" --profile "$RUN_DIR/profile.yaml" \
      --calibration-dir "$DS_DIR/openvins" --run-dir "$RUN_DIR")
    set +e
    ros2 run ppb_vio_vinsfusion vinsfusion_serial "$ENTRY" "$BAG" "$RUN_DIR/estimator" \
      > "$RUN_DIR/estimator.log" 2>&1
    rc=$?
    set -e
    ;;
  orbslam3)
    # ORB-SLAM3 settings generated from the same Kalibr rig (<dataset>/openvins/).
    PROFILE_FILE=$PROFILE
    [ -f "$PROFILE_FILE" ] || PROFILE_FILE=$REPO/src/ppb_vio/config/estimators/$PROFILE.yaml
    [ -f "$PROFILE_FILE" ] || { echo "estimator profile not found: $PROFILE" >&2; exit 1; }
    cp "$PROFILE_FILE" "$RUN_DIR/profile.yaml"
    ENTRY=$("${TOOLS_PY[@]}" "$REPO/tools/orbslam3_config.py" --profile "$RUN_DIR/profile.yaml" \
      --calibration-dir "$DS_DIR/openvins" --platform "$PLATFORM" --run-dir "$RUN_DIR")
    VOCABULARY=${ORBSLAM3_WS:-/opt/vio/orbslam3_ws}/src/ORB_SLAM3/Vocabulary/ORBvoc.txt
    set +e
    ros2 run ppb_vio_orbslam3 orbslam3_serial "$ENTRY" "$VOCABULARY" "$BAG" "$RUN_DIR/estimator" \
      > "$RUN_DIR/estimator.log" 2>&1
    rc=$?
    set -e
    ;;
  *) echo "no offline runner for frontend '$FRONTEND' yet" >&2; exit 2 ;;
esac
tail -1 "$RUN_DIR/estimator.log"
if [ "$rc" -eq 3 ]; then echo "FAIL: $FRONTEND never initialized" | tee "$RUN_DIR/summary.txt"; exit 1; fi
[ "$rc" -eq 0 ] || { echo "$FRONTEND failed (exit $rc); see $RUN_DIR/estimator.log" >&2; exit 1; }

echo "== /vio/odom + /vio/status (offline adapter)"
"${TOOLS_PY[@]}" "$REPO/tools/offline_adapter.py" --input "$RUN_DIR/estimator/odom" \
  --profile "$RUN_DIR/profile.yaml" --platform "$PLATFORM" --output "$RUN_DIR/record" \
  > "$RUN_DIR/adapter.json"

echo "== evaluating"
ACC_ARGS=()
[ "$ACCEPTANCE" != none ] && ACC_ARGS=(--acceptance "$ACCEPTANCE")
# A frontend fed every Nth frame (profile input.frame_stride) outputs a pose every N frames,
# wider than the default 0.25 s ground-truth interpolation window. Unless VIO_MAX_BRACKET is
# set, use 1.5x the output spacing (still never bridges a missing output), at least 0.25 s.
MAX_BRACKET=${VIO_MAX_BRACKET:-}
if [ -z "$MAX_BRACKET" ] && [ -f "$RUN_DIR/estimator/serial_summary.json" ]; then
  MAX_BRACKET=$("${TOOLS_PY[@]}" -c 'import json, sys
p = json.load(open(sys.argv[1])).get("output_period_s_median")
print(round(max(0.25, 1.5 * p), 3) if p else "")' "$RUN_DIR/estimator/serial_summary.json")
fi
[ -n "$MAX_BRACKET" ] && ACC_ARGS+=(--max-bracket "$MAX_BRACKET")
echo "max_bracket_s: ${MAX_BRACKET:-0.25}" >> "$RUN_DIR/run_info.yaml"
"${TOOLS_PY[@]}" "$REPO/tools/evaluate_run.py" --run-dir "$RUN_DIR" --offline \
  --dataset "$DS_DIR/dataset.yaml" --sensor-bag "$BAG" "${ACC_ARGS[@]}" | tee "$RUN_DIR/summary.txt"
