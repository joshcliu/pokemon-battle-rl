#!/usr/bin/env bash
# Style bots: PPO opponents trained vs BC with a style reward (offense, preserve, guard, tempo)
# on training rosters only, then the frozen planner vs each bot on the 16 reserved rosters.
# Resumable: after preemption or a timeout just resubmit the same command.
#   sbatch --export=ALL,STAGE=check scripts/engaging/style.sbatch              # smoke test
#   sbatch --export=ALL,STAGE=train,STYLE=offense scripts/engaging/style.sbatch  # one per style
#   sbatch --export=ALL,STAGE=score scripts/engaging/style.sbatch              # after all four
#   learning-rate sweep: STAGE=train,STYLE=guard,VARIANT=lr3e-4 (lr3e-5/lr1e-4/lr3e-4/lr1e-3), then STAGE=sweep
#   add VARIANT=hard to train/score the stronger version (4x decisions, higher lr, 3x bonus)
#SBATCH --job-name=style-bots
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=350G
#SBATCH --time=48:00:00
#SBATCH --output=runs/slurm-%j.log
set -euo pipefail
cd ~/pokemon-battle-rl
cache="$PWD/.cache/vgcbench-external"
export PYTHONPATH="$cache/packages:$cache/source"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
py=".venv/bin/python -u scripts/style_bots_mb.py"
jobs=${JOBS:-32}
step() { echo "=== $(date '+%F %T') $*"; $py "$@"; }
echo "node $(hostname), $(nproc) CPUs, $jobs workers, stage ${STAGE:-?}, style ${STYLE:-}"
case "${STAGE:?set STAGE to check, train, sweep or score}" in
check) step check ;;
sweep) step sweep --style "${STYLE:-guard}" ;;
train) step train --style "${STYLE:?set STYLE}" --seed "${SEED:-2}" --variant "${VARIANT:-base}" --jobs "$jobs" ;;
score)
    # Optional: ARMS="start style-offense-2", LIMIT=<first N cells>, FOLDER=<fresh folder>.
    # With FOLDER set the games go to runs/.../style-bots/<FOLDER> and the report is skipped.
    step score --variant "${VARIANT:-base}" --jobs "$jobs" ${ARMS:+--arms $ARMS} \
        ${LIMIT:+--limit "$LIMIT"} ${FOLDER:+--folder "$FOLDER"}
    [ -n "${FOLDER:-}" ] || step report --variant "${VARIANT:-base}"
    ;;
esac
echo "=== $(date '+%F %T') finished"
