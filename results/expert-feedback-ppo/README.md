# Does extra planner feedback help a round-2 policy during PPO?

This follow-up starts from [Carol Li’s four round-2 expert-iteration checkpoints](../sketch5-mb-expert-iteration/README.md). Her experiment updated both the policy and the planner’s leaf value. Here the planner and its leaf weights are frozen. PPO samples the actual commands. At selected decisions the planner supplies a probability distribution over its candidate commands as an auxiliary learning target.

## Results

## Reproduction

Use the pinned simulator, external VGC-Bench assets and Python environment from [the project setup](../../docs/vgcbench.md). From this checkout, run:

```sh
.venv/bin/python scripts/restore_mb_planner_weights.py
mkdir -p runs/sketch5-mb-expert-iteration
ln -s ../../results/sketch5-mb-expert-iteration/weights/round-2 runs/sketch5-mb-expert-iteration/round-2
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source"
.venv/bin/python scripts/mb_expert_feedback_ppo.py collect --jobs 4
.venv/bin/python scripts/mb_expert_feedback_ppo.py fit --jobs 4
.venv/bin/python scripts/mb_expert_feedback_ppo.py evaluate --jobs 5
.venv/bin/python scripts/mb_expert_feedback_ppo.py evaluate --search --jobs 5
.venv/bin/python scripts/report_expert_feedback_ppo.py
```

Create the round-2 symlink on a fresh checkout. The [experiment protocol](protocol.md) specifies the training, held-out diagnostic and evaluation schedules. The [runner](../../scripts/mb_expert_feedback_ppo.py) records the legal action distribution, sampled command, original log probability and GAE advantage. The [analysis](../../scripts/report_expert_feedback_ppo.py) checks that all three methods faced the same teams with the same ordered lineups, simulator seeds and seats. Primary differences are changes in win percentage under each deployment. Intervals resample both roster axes with 10,000 draws, conditional on the four model seeds.
