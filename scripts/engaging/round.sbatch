#!/usr/bin/env bash
# Expert iteration on one Engaging node. mit_preemptable (free, up to 1024 CPUs, 48 h)
# starts much sooner than mit_normal; if preempted, Slurm requeues it and finished work is kept.
# Every stage skips work already saved, so after a timeout just resubmit:
#   sbatch scripts/engaging/round.sbatch            # round-0 replay + round 1
#   ROUND=1 sbatch scripts/engaging/round.sbatch    # round 2 (needs round 1 done)
#SBATCH --job-name=expert-iteration
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=350G
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm-%j.log
set -euo pipefail
cd ~/pokemon-battle-rl
cache="$PWD/.cache/vgcbench-external"
export PYTHONPATH="$cache/packages:$cache/source"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
py=".venv/bin/python -u scripts/mb_expert_iteration.py"
# Each worker also runs Node simulator and search processes, so leave cores for them.
jobs=${JOBS:-32}
round=${ROUND:-0}
step() { echo "=== $(date '+%F %T') $*"; $py "$@"; }
echo "node $(hostname), $(nproc) CPUs, $jobs workers, round $round -> $((round + 1))"
if [ "$round" = 0 ]; then
    step evaluate --round 0 --kind planner --jobs "$jobs"
fi
step collect --round "$round" --jobs "$jobs"
# Round 1 kept the last epoch (as on the Mac); later rounds keep the best held-out epoch.
if [ "$round" = 0 ]; then step train --round 0; else step train --round "$round" --best-epoch; fi
step evaluate --round "$((round + 1))" --kind planner --jobs "$jobs"
step evaluate --round "$((round + 1))" --kind student --jobs "$jobs"
step summarize
echo "=== $(date '+%F %T') round $((round + 1)) finished"
