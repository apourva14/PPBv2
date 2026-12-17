#!/usr/bin/env bash
# Install the MAC-VO bench on a GPU workstation without Docker. Mirrors
# docker/Dockerfile.gpu; needs only python3.10 (the venv module, not ensurepip) and an
# NVIDIA driver. Layout and variables: scripts/gpu_host_env.sh.
#
#   PPB_ROOT=~/ppbv2 PPBv2_VIO/scripts/gpu_host_setup.sh [--wheelhouse DIR]
#
# Online by default (PyPI, Hugging Face). With --wheelhouse, installs offline from a
# wheelhouse built elsewhere (scripts/build_gpu_wheelhouse.sh).
# Expects, already in $PPB_ROOT: PPBv2-1/ (this repository), macvo/ (MAC-VO at the
# pinned commit, with submodules), data/models/macvo/ (scripts/fetch_macvo_models.sh).
set -euo pipefail

MACVO_COMMIT=8683b532d6f6e8981f6b1a646fb5f52f02c1ea61
PIP_VERSION=24.2
# What python3.10's ensurepip would add; triton (torch.compile) imports setuptools.
SETUPTOOLS_VERSION=65.5.0
WHEELS=""
case "${1:-}" in
  "") ;;
  --wheelhouse) WHEELS=$(cd "$2" && pwd) ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/scripts/gpu_host_env.sh"

[ "$(git -C "$MACVO_ROOT" rev-parse HEAD)" = "$MACVO_COMMIT" ] \
  || { echo "$MACVO_ROOT is not MAC-VO $MACVO_COMMIT" >&2; exit 1; }
[ -f "$VIO_DATA/models/macvo/MACVO_FrontendCov.pth" ] \
  || { echo "missing $VIO_DATA/models/macvo/MACVO_FrontendCov.pth" >&2; exit 1; }

pip_wheel() {   # path of the pip wheel: from the wheelhouse, or downloaded from PyPI
  if [ -n "$WHEELS" ]; then ls "$WHEELS"/pip/pip-$PIP_VERSION-*.whl; return; fi
  mkdir -p "$PPB_ROOT/cache"
  python3 - "$PIP_VERSION" "$PPB_ROOT/cache" <<'PY'
import json, sys, urllib.request
from pathlib import Path
version, cache = sys.argv[1], Path(sys.argv[2])
meta = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/pip/{version}/json'))
url = next(u['url'] for u in meta['urls'] if u['packagetype'] == 'bdist_wheel')
out = cache / url.rsplit('/', 1)[1]
if not out.is_file():
    out.write_bytes(urllib.request.urlopen(url).read())
print(out)
PY
}

new_venv() {   # <dir>: venv with pip + setuptools, as ensurepip makes it, without ensurepip
  if [ ! -x "$1/bin/pip" ]; then
    python3 -m venv --without-pip "$1"
    local whl
    whl=$(pip_wheel)
    "$1/bin/python" "$whl/pip" install --quiet --no-index "$whl"
  fi
  if [ -n "$WHEELS" ]; then
    "$1/bin/python" -m pip install --quiet --no-index --find-links "$WHEELS/pip" \
      "setuptools==$SETUPTOOLS_VERSION"
  else
    "$1/bin/python" -m pip install --quiet "setuptools==$SETUPTOOLS_VERSION"
  fi
}

MACVO_SRC=(); TOOLS_SRC=()
[ -n "$WHEELS" ] && MACVO_SRC=(--no-index --find-links "$WHEELS/macvo") \
                 && TOOLS_SRC=(--no-index --find-links "$WHEELS/tools")

echo "== $MACVO_PYTHON"
new_venv "$PPB_ROOT/venv-macvo"
"$MACVO_PYTHON" -m pip install --quiet "${MACVO_SRC[@]}" -r "$HERE/docker/requirements-macvo.txt"
"$MACVO_PYTHON" -m pip check
"$MACVO_PYTHON" -m pip freeze > "$PPB_ROOT/macvo-requirements.freeze.txt"

echo "== $VIO_TOOLS_PYTHON"
new_venv "$PPB_ROOT/venv-tools"
"$VIO_TOOLS_PYTHON" -I -m pip install --quiet --no-deps "${TOOLS_SRC[@]}" \
  -r "$HERE/docker/requirements-tools.lock.txt"
"$VIO_TOOLS_PYTHON" -I -m pip check

# MAC-VO's FlowFormer asks timm for ImageNet weights of its image encoder when it is
# built (then loads its own checkpoint over them); runs use this cache offline.
echo "== $HF_HUB_CACHE"
if [ -n "$WHEELS" ]; then
  mkdir -p "$HF_HUB_CACHE" && cp -a "$WHEELS/hf-hub/." "$HF_HUB_CACHE/"
else
  HF_HUB_OFFLINE=0 "$MACVO_PYTHON" -c "
from huggingface_hub import hf_hub_download
for f in ('model.safetensors', 'config.json'):
    hf_hub_download('timm/twins_svt_large.in1k', f)"
fi

# MAC-VO loads ./Model/<weights> relative to its root.
if [ ! -e "$MACVO_ROOT/Model" ]; then
  ln -s "$VIO_DATA/models/macvo" "$MACVO_ROOT/Model"
fi
echo "mac_vo $MACVO_COMMIT" > "$VIO_VERSIONS"

"$MACVO_PYTHON" -c "
import torch, xformers, pypose, cv2, rosbags
from torch.utils._triton import has_triton
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'xformers', xformers.__version__)
print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')
assert torch.cuda.is_available()
assert has_triton(), 'triton unusable: MAC-VO falls back to slower eager kernels'"
echo "done: source $HERE/scripts/gpu_host_env.sh, then scripts/run_bench.sh macvo ..."
