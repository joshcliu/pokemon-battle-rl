#!/usr/bin/env bash
# Opponent #6: the table-solving bot (scripts/table_solver_mb.py, experimental/strategy-notes/table-solver-opponent-plan.md).
# Resumable: every stage keeps finished shards/blocks, so after preemption just resubmit.
#   sbatch --export=ALL,STAGE=check scripts/engaging/table.sbatch     # value refit, smoke test + timing
#   sbatch --export=ALL,STAGE=train scripts/engaging/table.sbatch     # value refit, training rosters, pick
#   sbatch --export=ALL,STAGE=measure scripts/engaging/table.sbatch   # reserved rosters (after review)
#SBATCH --job-name=table-solver
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=350G
#SBATCH --time=48:00:00
#SBATCH --output=runs/slurm-table-%j.log
set -euo pipefail
cd ~/pokemon-battle-rl
cache="$PWD/.cache/vgcbench-external"
export PYTHONPATH="$cache/packages:$cache/source"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
py=".venv/bin/python -u scripts/table_solver_mb.py"
jobs=${JOBS:-32}
step() { echo "=== $(date '+%F %T') $*"; $py "$@"; }
echo "node $(hostname), $(nproc) CPUs, $jobs workers, stage ${STAGE:-check}"
case "${STAGE:-check}" in
check)
    step value --jobs "$jobs"  # the bots need the refit leaf value
    step check
    ;;
train)
    step value --jobs "$jobs"
    step train-score --jobs "$jobs"
    step train-report
    ;;
measure)
    step score --jobs "$jobs"
    step report
    ;;
esac
echo "=== $(date '+%F %T') finished"
