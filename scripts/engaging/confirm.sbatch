#!/usr/bin/env bash
# Third prospective test on Engaging: freeze the selected expert-iteration round, then play
# the reserved matrix with matched reply-deep and native controls, then audit and report.
# Resumable: finished game shards are kept, so after preemption or a timeout just resubmit.
#   sbatch scripts/engaging/confirm.sbatch
# The published run froze on a login node and then split scoring into one job per seed
# (`confirm_mb_expert_iteration.py score --seeds S`), then ran `report` after all four.
#SBATCH --job-name=ei-confirm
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
py=".venv/bin/python -u scripts/confirm_mb_expert_iteration.py"
jobs=${JOBS:-32}
step() { echo "=== $(date '+%F %T') $*"; $py "$@"; }
step freeze
step score --jobs "$jobs"
echo "=== $(date '+%F %T') test finished"
