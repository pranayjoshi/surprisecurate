#!/usr/bin/env bash
# Cache V-JEPA 2 latents for the real-data phase: wenyixu101/so101-pick-and-place (SO-101 teleop,
# 50 episodes, 25 fps), pinned to the revision Physlint audited. See docs/real_dataset.md.
# Resumable: re-running skips finished episodes. Log: <out>/encode.log.
#
#   scripts/cache_real_so101_teleop.sh                 # fixed top camera -> cache_real/so101_teleop/
#   scripts/cache_real_so101_teleop.sh wrist           # wrist camera     -> cache_real/so101_teleop_wrist/
#
# stride 5 at 25 fps = 5 latent steps per second, the same latent rate as v1 (30 fps, stride 6).
set -euo pipefail
cd "$(dirname "$0")/.."
CAM="${1:-top}"
case "$CAM" in
  top) OUT=cache_real/so101_teleop ;;
  wrist) OUT=cache_real/so101_teleop_wrist ;;
  *) echo "camera must be top or wrist" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
.venv/bin/python -m surprisecurate.features \
  --repo-id wenyixu101/so101-pick-and-place \
  --revision 1dec6e13f0273e1ad9729215771fffafa16b710e \
  --camera-key "observation.images.$CAM" \
  --clip-len 8 --stride 5 --batch 8 \
  --out "$OUT/" 2>&1 | grep --line-buffered -v '^objc\[' | tee -a "$OUT/encode.log"
.venv/bin/python scripts/check_cache.py --cache "$OUT/"
