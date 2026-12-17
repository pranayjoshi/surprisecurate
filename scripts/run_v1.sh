#!/usr/bin/env bash
# SurpriseCurate v1 offline experiment: split -> rule flags -> OOF surprise -> subsets -> sweep -> report/charts.
# Resumable: rerun the same command to continue; finished pieces are reused.
#
#   scripts/run_v1.sh                       # real cache in cache/, results in results/
#   scripts/run_v1.sh cache/ results/ --seeds 1        # quick single-seed pass
#   scripts/run_v1.sh --synthetic /tmp/synth results_synth/   # generate a synthetic cache first
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"

if [[ "${1:-}" == "--synthetic" ]]; then
  SYN="${2:?synthetic cache dir}"; shift 2
  [[ -f "$SYN/manifest.json" ]] || "$PY" -m surprisecurate.synthetic --out "$SYN" --n 100 --T 150 --D 1024 --A 6
  CACHE="$SYN"
else
  CACHE="${1:-cache}"; [[ $# -gt 0 ]] && shift
fi
OUT="${1:-results}"; [[ $# -gt 0 ]] && shift

[[ -f "$CACHE/manifest.json" ]] || echo "warning: $CACHE/manifest.json not found (cache may be incomplete)" >&2
"$PY" -m surprisecurate.experiment --cache "$CACHE" --out "$OUT" "$@"
