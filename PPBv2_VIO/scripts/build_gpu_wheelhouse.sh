#!/usr/bin/env bash
# Build the wheelhouse scripts/gpu_host_setup.sh installs from, on any machine with
# Docker and internet (an Apple-silicon laptop included: the container is linux/amd64).
# For GPU workstations that cannot reach PyPI themselves (e.g. no working DNS).
#
#   PPBv2_VIO/scripts/build_gpu_wheelhouse.sh <out-dir>     (~5 GB)
#
# <out-dir>/pip     pip 24.2 + setuptools 65.5.0 (the host python3 may lack ensurepip)
# <out-dir>/macvo   docker/requirements-macvo.txt, CPython 3.10 x86_64 (Ubuntu 22.04 host)
# <out-dir>/tools   docker/requirements-tools.lock.txt
# <out-dir>/hf-hub  timm/twins_svt_large.in1k: MAC-VO's FlowFormer asks timm for these
#                   ImageNet weights when it is built, before loading its own checkpoint
#                   over them; copy to $PPB_ROOT/hf-hub (scripts/gpu_host_env.sh).
set -euo pipefail

[ $# -eq 1 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
mkdir -p "$1"
OUT=$(cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")/.." && pwd)

docker run --rm --platform linux/amd64 -v "$OUT:/wheels" -v "$HERE/docker:/req:ro" \
  python:3.10-slim-bullseye bash -euo pipefail -c '
export PIP_DISABLE_PIP_VERSION_CHECK=1
pip download --no-deps -d /wheels/pip pip==24.2 setuptools==65.5.0
pip wheel -w /wheels/macvo -r /req/requirements-macvo.txt
pip wheel --no-deps -w /wheels/tools -r /req/requirements-tools.lock.txt
pip install --quiet huggingface_hub==0.26.2
python -c "
from huggingface_hub import hf_hub_download
for f in (\"model.safetensors\", \"config.json\"):
    print(hf_hub_download(\"timm/twins_svt_large.in1k\", f, cache_dir=\"/wheels/hf-hub\"))
"
du -sh /wheels/*'
echo "wheelhouse: $OUT"
