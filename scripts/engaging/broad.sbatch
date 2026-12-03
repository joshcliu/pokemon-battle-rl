#!/usr/bin/env bash
# Frozen expert-iteration planner vs VGC-Bench's three heuristic bots on the 16 reserved rosters.
# Measurement only. Resumable: finished shards are kept, so after preemption just resubmit.
#   sbatch scripts/engaging/broad.sbatch                (all three bots in one job)
#   sbatch --export=ALL,BOTS=random scripts/engaging/broad.sbatch   (one bot per job)
#SBATCH --job-name=ei-broad
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=350G
#SBATCH --time=4:00:00
#SBATCH --output=runs/slurm-%j.log
set -euo pipefail
cd ~/pokemon-battle-rl
cache="$PWD/.cache/vgcbench-external"
export PYTHONPATH="$cache/packages:$cache/source"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
py=".venv/bin/python -u scripts/broad_opponents_mb_expert_iteration.py"
echo "=== $(date '+%F %T') score"
$py score --jobs "${JOBS:-32}" ${BOTS:+--bots $BOTS}
echo "=== $(date '+%F %T') report"
$py report ${BOTS:+--bots $BOTS}
echo "=== $(date '+%F %T') finished"
