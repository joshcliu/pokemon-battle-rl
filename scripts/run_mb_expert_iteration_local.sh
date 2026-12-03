#!/usr/bin/env bash
# Round-0 replay, then round 1 of expert iteration on one machine (used on an 8-core Mac).
# Stops at the first failure; every stage skips work already saved.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
py=".venv/bin/python -u scripts/mb_expert_iteration.py"
jobs=7
step() { echo "=== $(date '+%F %T') $*"; $py "$@"; }
step evaluate --round 0 --kind planner --jobs "$jobs"
step collect --round 0 --jobs "$jobs"
step train --round 0
step evaluate --round 1 --kind planner --jobs "$jobs"
step evaluate --round 1 --kind student --jobs "$jobs"
step summarize
echo "=== $(date '+%F %T') round 1 finished"
