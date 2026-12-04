#!/usr/bin/env bash
# Opponent #3: frozen expert-iteration planner vs the BC battle pilot with other team previews
# (bc-native control, random, listed first four) on the 16 reserved rosters. Measurement only.
# Resumable: finished shards are kept, so after preemption or a timeout just resubmit.
#   sbatch scripts/engaging/preview.sbatch
#   sbatch --export=ALL,ARMS="bc-native random" scripts/engaging/preview.sbatch
#SBATCH --job-name=preview-panel
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=350G
#SBATCH --time=8:00:00
#SBATCH --output=runs/slurm-%j.log
set -euo pipefail
cd ~/pokemon-battle-rl
cache="$PWD/.cache/vgcbench-external"
export PYTHONPATH="$cache/packages:$cache/source"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
py=".venv/bin/python -u scripts/preview_panel_mb.py"
echo "=== $(date '+%F %T') score"
$py score --jobs "${JOBS:-32}" ${ARMS:+--arms $ARMS}
echo "=== $(date '+%F %T') report"
$py report ${ARMS:+--arms $ARMS}
echo "=== $(date '+%F %T') finished"
