#!/usr/bin/env bash
# GTSAM fusion bench run (IMU + visual odometry + wheel odometry, + GNSS): fuse, then score exactly
# like a frontend run (offline adapter -> /vio/odom contract -> evaluate_run).
#
#   scripts/run_gtsam_fusion.sh <rosario_v1|ppbv2> <SEQUENCE> --visual-run RUN_DIR \
#       [--gnss none|outages|always] [--profile NAME|PATH] [--tag TAG]
#
#   --visual-run a bench run of the same recording with estimator/relative_motion.npz
#                (MAC-VO; may be the sequence's colour copy, the stamps are the same) or
#                relative_motion.csv (ORB-SLAM3, stereo-inertial or stereo)
#   --gnss       none (default): scored with the usual aligned ATE. outages: GNSS fused
#                except in simulated outages; summary adds the drift inside each outage
#                (the honest number on Rosario, whose GNSS is also the ground truth).
#                always: circular sanity check.
#   --profile    fusion profile (src/ppb_vio/config/fusion/; default gtsam_<dataset> for
#                MAC-VO, gtsam_orbslam3[_stereo]_<dataset> for ORB-SLAM3)
#
# Host paths as run_bench.sh (scripts/gpu_host_env.sh); FUSION_PYTHON is the GTSAM venv.
# Writes <data>/runs/<UTC>_fusion_gtsam_<SEQUENCE>_<gnss>[_TAG]/. Exit: 0 pass, 1 fail, 2 usage.
set -euo pipefail

usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 2 ] || usage
DATASET=$1; SEQUENCE=$2; shift 2
VISUAL_RUN=""; GNSS=none; PROFILE=""; TAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --visual-run) VISUAL_RUN=$2; shift 2 ;;
    --gnss) GNSS=$2; shift 2 ;;
    --profile) PROFILE=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    *) usage ;;
  esac
done
if [ -n "$VISUAL_RUN" ] && [ -f "$VISUAL_RUN/estimator/relative_motion.npz" ]; then
  DEFAULT_PROFILE=gtsam_$DATASET
elif [ -n "$VISUAL_RUN" ] && [ -f "$VISUAL_RUN/estimator/relative_motion.csv" ]; then
  DEFAULT_PROFILE=gtsam_orbslam3_$DATASET
  grep -q '"mode": "stereo"' "$VISUAL_RUN/estimator/serial_summary.json" \
    && DEFAULT_PROFILE=gtsam_orbslam3_stereo_$DATASET
else
  echo "need --visual-run with estimator/relative_motion.npz or .csv" >&2; exit 2
fi

REPO=${VIO_REPO:-/ppbv2_vio}
DATA=${VIO_DATA:-/data}
TOOLS_PY=("${VIO_TOOLS_PYTHON:-/opt/vio-tools/bin/python}" -I)
FUSION_PY=("${FUSION_PYTHON:-/opt/fusion-venv/bin/python}" -I)
DS_DIR=$DATA/$DATASET/$SEQUENCE
PROFILE=${PROFILE:-$DEFAULT_PROFILE}
PROFILE_FILE=$PROFILE
[ -f "$PROFILE_FILE" ] || PROFILE_FILE=$REPO/src/ppb_vio/config/fusion/$PROFILE.yaml
[ -f "$PROFILE_FILE" ] || { echo "fusion profile not found: $PROFILE" >&2; exit 1; }
PLATFORM=$DS_DIR/platform.yaml
[ -f "$PLATFORM" ] || PLATFORM=$REPO/src/ppb_vio/config/platforms/$DATASET.yaml

RUN_DIR=$DATA/runs/$(date -u +%Y%m%dT%H%M%SZ)_fusion_gtsam_${SEQUENCE}_${GNSS}${TAG:+_$TAG}
mkdir -p "$RUN_DIR"
cp "$PROFILE_FILE" "$RUN_DIR/profile.yaml"
{
  echo "mode: fusion_gtsam_offline"
  echo "dataset: $DATASET"
  echo "sequence: $SEQUENCE"
  echo "profile: $PROFILE"
  echo "gnss: $GNSS"
  echo "visual_run: $VISUAL_RUN"
  echo "input_bag: $DS_DIR/ros2_bag"
  echo "repo_commit: $(git -c safe.directory='*' -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "repo_dirty: $(git -c safe.directory='*' -C "$REPO" status --porcelain 2>/dev/null | grep -q . && echo true || echo false)"
  echo "gtsam: $("${FUSION_PY[@]}" -c 'from importlib.metadata import version; print(version("gtsam"))' 2>/dev/null || echo unknown)"
} > "$RUN_DIR/run_info.yaml"
echo "== run directory: $RUN_DIR"

echo "== GTSAM fusion (gnss: $GNSS)"
"${FUSION_PY[@]}" "$REPO/tools/gtsam_fusion.py" --profile "$RUN_DIR/profile.yaml" \
  --visual-run "$VISUAL_RUN" --sensor-bag "$DS_DIR/ros2_bag" --dataset "$DS_DIR/dataset.yaml" \
  --platform "$PLATFORM" --calibration-dir "$DS_DIR/openvins" --run-dir "$RUN_DIR" \
  --gnss "$GNSS" 2>&1 | tee "$RUN_DIR/fusion.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "fusion failed; see $RUN_DIR/fusion.log" >&2; exit 1; }

echo "== /vio/odom + /vio/status (offline adapter)"
"${TOOLS_PY[@]}" "$REPO/tools/offline_adapter.py" --input "$RUN_DIR/estimator/odom" \
  --profile "$RUN_DIR/profile.yaml" --platform "$PLATFORM" --output "$RUN_DIR/record" \
  > "$RUN_DIR/adapter.json"

echo "== evaluating"
# One pose per keyframe: match ground truth across 1.5x the keyframe spacing (>= 0.25 s).
MAX_BRACKET=$("${TOOLS_PY[@]}" -c 'import json, sys
p = json.load(open(sys.argv[1]))["output_period_s_median"]
print(round(max(0.25, 1.5 * p), 3))' "$RUN_DIR/estimator/fusion_summary.json")
echo "max_bracket_s: $MAX_BRACKET" >> "$RUN_DIR/run_info.yaml"
set +e
"${TOOLS_PY[@]}" "$REPO/tools/evaluate_run.py" --run-dir "$RUN_DIR" --offline \
  --dataset "$DS_DIR/dataset.yaml" --sensor-bag "$DS_DIR/ros2_bag" \
  --acceptance "$REPO/tools/acceptance.yaml" --max-bracket "$MAX_BRACKET" | tee "$RUN_DIR/summary.txt"
rc=${PIPESTATUS[0]}
set -e
if [ "$GNSS" != none ] && ! grep -q '^gnss:' "$DS_DIR/dataset.yaml"; then
  echo "(gnss: $GNSS - the reference is the same RTK track that was fused, so the ATE above" \
       "is not an independent score; use the outage drift below)" | tee -a "$RUN_DIR/summary.txt"
fi
if [ "$GNSS" != none ] && grep -q '^gnss:' "$DS_DIR/dataset.yaml"; then
  "${TOOLS_PY[@]}" -c 'import json, sys
s = json.load(open(sys.argv[1]))
for k, e in (s.get("causal_absolute_error") or {}).items():
    if e:
        print("unaligned error, {}: horizontal rms {horizontal_rms_m} m (max {horizontal_max_m}), "
              "lateral rms {lateral_rms_m} m (max {lateral_max_m}), heading rms "
              "{heading_rms_deg} deg".format(k, **e))' \
    "$RUN_DIR/estimator/fusion_summary.json" | tee -a "$RUN_DIR/summary.txt"
fi
if [ "$GNSS" = outages ]; then
  "${TOOLS_PY[@]}" -c 'import json, sys
s = json.load(open(sys.argv[1]))
for name in ("causal", "smoothed"):
    d = s[name + "_outage_drift"]
    if not d["outages"]:
        print("no outages"); break
    print("outage drift ({}) mean end error {mean_end_error_m} m, max {max_error_m} m, "
          "{mean_end_error_per_100m} m per 100 m".format(name, **d))
    for r in d["outages"]:
        print("   outage at {start_s:6.1f} s, {length_s:5.1f} s, {distance_m:5.1f} m: end "
              "{end_error_m:.2f} m (horizontal {end_horizontal_m:.2f}), "
              "max {max_error_m:.2f} m".format(**r))' \
    "$RUN_DIR/estimator/fusion_summary.json" | tee -a "$RUN_DIR/summary.txt"
fi
exit "$rc"
