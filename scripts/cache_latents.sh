#!/usr/bin/env bash
# Cache V-JEPA 2 latents for the v1 dataset. Resumable: re-running skips finished episodes.
# The v1 cache took 39 min of encode time on MPS (manifest.json: encode_seconds_total); the log goes to cache/encode.log.
# The dataset revision is pinned to the commit the v1 cache was built from.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p cache
.venv/bin/python -m surprisecurate.features \
  --repo-id RoboColosseum/so101-stack-cubes \
  --revision 14dfe1059c1c3be29244612d0f1eb0a03aa78a98 \
  --camera-key observation.images.front \
  --clip-len 8 --stride 6 --batch 8 \
  --out cache/ 2>&1 | grep --line-buffered -v '^objc\[' | tee -a cache/encode.log
.venv/bin/python scripts/check_cache.py --cache cache/
