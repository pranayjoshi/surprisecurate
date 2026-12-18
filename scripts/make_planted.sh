#!/usr/bin/env bash
# Build the planted-corruption caches for the dose-response study: cache_planted/p00, p10, p20, p40.
# Each is a full copy of cache/ with 0/10/20/40% of the POOL corrupted (nested, types balanced, seeded);
# TEST episodes are byte-identical copies. Only frozen_camera episodes are re-encoded with V-JEPA 2
# (needs the dataset's front-camera videos; staged in cache_planted/_frozen_reencoded/, so a killed run
# resumes). Sanity numbers go to cache_planted/sanity.json, the log to cache_planted/build.log.
#
#   scripts/make_planted.sh                 # defaults below
#   SEED=1 OUT=cache_planted_s1 scripts/make_planted.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-cache_planted}"
SEED="${SEED:-0}"
mkdir -p "$OUT"
"$PY" -m surprisecurate.corrupt \
  --cache cache --split results/split.json --out "$OUT" \
  --levels 0 0.1 0.2 0.4 --seed "$SEED" "$@" 2>&1 | grep --line-buffered -v '^objc\[' | tee -a "$OUT/build.log"
