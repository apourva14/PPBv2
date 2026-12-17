#!/usr/bin/env bash
# Create the GTSAM fusion bench's virtualenv (CPU only, needs PyPI):
#   source PPBv2_VIO/scripts/gpu_host_env.sh && "$VIO_REPO/scripts/setup_fusion_venv.sh"
# Location: the venv of $FUSION_PYTHON. Run under the DNS wrapper where DNS is broken.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${FUSION_PYTHON:?source scripts/gpu_host_env.sh first}
[ -x "$PY" ] || python3 -m venv "$(dirname "$(dirname "$PY")")"
"$PY" -m pip install --quiet -r "$HERE/docker/requirements-fusion.txt"
"$PY" -c 'import gtsam, numpy, rosbags, yaml; from importlib.metadata import version as v; print("gtsam", v("gtsam"), "numpy", v("numpy"))'
