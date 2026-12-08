#!/usr/bin/env bash
# Download the MAC-VO pretrained weights (MIT, trained on TartanAir by CMU AirLab).
# Runs on the host or in the container; skips files that are already complete.
#
#   scripts/fetch_macvo_models.sh [DEST]     (default DEST: data/models/macvo)
#
# MACVO_FrontendCov.pth (77 MB) is the flow + depth + covariance network every MAC-VO
# configuration needs. MACVO_posenet.pkl is only for the TartanVO motion model, which
# the configurations used here (StaticMotionModel) do not load; pass --posenet to get it.
set -euo pipefail

BASE=https://github.com/MAC-VO/MAC-VO/releases/download/model
HERE=$(cd "$(dirname "$0")/.." && pwd)
FILES=(MACVO_FrontendCov.pth)
DEST=""
for arg in "$@"; do
  case "$arg" in
    --posenet) FILES+=(MACVO_posenet.pkl) ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
    *) DEST=$arg ;;
  esac
done
DEST=${DEST:-$HERE/data/models/macvo}
mkdir -p "$DEST"

for f in "${FILES[@]}"; do
  remote=$(curl -fsSIL "$BASE/$f" | tr -d '\r' | sed -n 's/^[Cc]ontent-[Ll]ength: //p' | tail -1)
  if [ -f "$DEST/$f" ] && [ "$(wc -c < "$DEST/$f" | tr -d ' ')" = "$remote" ]; then
    echo "== $f (complete)"
  else
    echo "== $f"
    curl -fSL --retry 5 --retry-delay 10 -o "$DEST/$f" "$BASE/$f"
  fi
done
# Upstream publishes no checksums; record what was downloaded with each run's evidence.
(cd "$DEST" && { command -v sha256sum >/dev/null && sha256sum "${FILES[@]}" || shasum -a 256 "${FILES[@]}"; } | tee SHA256SUMS)
echo "downloaded to $DEST"
