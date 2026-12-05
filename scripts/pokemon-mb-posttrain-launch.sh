#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=runs/sketch5-mb-posttraining-pilot
pids=()
for seed in 2 3 4 5; do
  for arm in "$@"; do
    stage=train
    if [[ "$arm" == grpo || "$arm" == ppo ]]; then stage=preview; fi
    .venv/bin/python -u scripts/vgc_posttrain.py "$stage" --arm "$arm" --seed "$seed" > "$run/$arm-$seed.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
