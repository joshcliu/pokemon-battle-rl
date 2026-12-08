# Does extra planner feedback help a round-2 policy during PPO?

This follow-up starts from [Carol Li’s four round-2 expert-iteration checkpoints](../sketch5-mb-expert-iteration/README.md). Her experiment updated both the policy and the planner’s leaf value. In this study the teacher stays fixed during training. During search-enabled evaluation, the tested actor supplies the move prior and the planner uses Carol’s frozen leaf values. PPO samples the actual commands. At selected decisions the planner supplies a probability distribution over its candidate commands as an auxiliary learning target.

## Results

One additional PPO update with planner feedback produced no clear win-rate gain under either deployment. The stronger weight recovered three standalone wins over outcome-only PPO, and both feedback weights won two fewer games with search. All four paired intervals versus outcome-only PPO include zero.

| Deployment | Carol’s round 2 | Outcome-only PPO | PPO + 0.25 feedback | PPO + 1.0 feedback |
|---|---:|---:|---:|---:|
| Standalone | 715/1024 (69.82%) | 707/1024 (69.04%) | 707/1024 (69.04%) | 710/1024 (69.34%) |
| Three-turn search | 446/512 (87.11%) | 448/512 (87.50%) | 446/512 (87.11%) | 446/512 (87.11%) |

Paired win-rate changes in percentage points with 95% roster-bootstrap intervals.

| Deployment | 0.25 vs PPO | 1.0 vs PPO | 1.0 vs 0.25 |
|---|---:|---:|---:|
| Standalone | +0.00 (-1.37 to +1.56) | +0.29 (-1.27 to +2.05) | +0.29 (-0.59 to +0.98) |
| Three-turn search | -0.39 (-2.54 to +1.56) | -0.39 (-4.30 to +2.73) | +0.00 (-2.15 to +1.76) |

Standalone gained/lost 11/11 wins at 0.25 and 22/19 at 1.0 versus outcome-only PPO. Three-turn search gained/lost 3/5 wins at 0.25 and 7/9 at 1.0 versus outcome-only PPO.

All three PPO updates used the same 2,477 training decisions from 256 sampled battles, including 672 positions with usable planner preferences. On the 64 separate probe battles, 0.25 feedback changed the outcome-only policy’s greedy move on 7 of 616 decisions. A weight of 1.0 changed 11. All three updated policies agreed with the planner on the same 106 of 170 labelled probe decisions. These counts measure move choice on fixed positions, whereas the win rates above measure full battles.

The stronger weight was chosen after inspecting the probe and before inspecting battle win rates. Results apply to one update from four pre-trained policies and one behavior-cloned opponent on the development teams. The same four starting policies, training data, seat assignments, native lineups and battle seeds were used in each comparison. We checked all 31 assets in the published frozen manifest. The outcome-only PPO parameter tensors matched across the two runs, and the unchanged controls reproduced every evaluation game in both runs.

[Primary summary](summary.json) · [Weight 1.0 summary](../expert-feedback-ppo-strong/summary.json) · [Paired comparison of weights](weight-comparison.json) · [Weight sensitivity protocol](weight-sensitivity-protocol.md) · [Standalone games](games-greedy.csv.gz) · [Search games](games-search.csv.gz) · [Probe move changes at 0.25](probe-action-changes.json) · [Probe move changes at 1.0](../expert-feedback-ppo-strong/probe-action-changes.json)

The earlier local run has a separate [record of its standalone games and interrupted search](../../experimental/planner-feedback/README.md).

## Reproduction

Use the pinned simulator, external VGC-Bench assets and Python environment from [the project setup](../../docs/vgcbench.md). The reported experiment ran on `sketch5.csail.mit.edu` starting from commit `fa04f0d039976ffa43493f43c13c5c476410bd3c`. To reproduce it, run the following commands from that checkout with the follow-up scripts.

```sh
.venv/bin/python scripts/restore_mb_planner_weights.py
mkdir -p runs/sketch5-mb-expert-iteration
ln -s ../../results/sketch5-mb-expert-iteration/weights/round-2 runs/sketch5-mb-expert-iteration/round-2
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$PWD/.cache/node-runtime/node_modules/.bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source"
.venv/bin/python scripts/mb_expert_feedback_ppo.py collect --jobs 4
.venv/bin/python scripts/mb_expert_feedback_ppo.py fit --jobs 4
.venv/bin/python scripts/mb_expert_feedback_ppo.py evaluate --jobs 5
.venv/bin/python scripts/mb_expert_feedback_ppo.py evaluate --search --jobs 5
.venv/bin/python scripts/report_expert_feedback_ppo.py
.venv/bin/python scripts/probe_expert_feedback_ppo.py
```

Create the round-2 symlink on a fresh checkout. The [experiment protocol](protocol.md) specifies the training, held-out diagnostic and evaluation schedules. The [runner](../../scripts/mb_expert_feedback_ppo.py) records the legal action distribution, sampled command, original log probability and GAE advantage. The [analysis](../../scripts/report_expert_feedback_ppo.py) checks that all three methods faced the same teams with the same ordered lineups, simulator seeds and seats. The primary outcome is standalone win rate with feedback versus outcome-only PPO. Search-enabled play is a secondary outcome. Intervals resample both roster axes with 10,000 draws, conditional on the four model seeds.

For the exploratory weight comparison, reuse the same saved training observations and run the following on Sketch5.

```sh
export PLANNER_PPO_WEIGHT=1.0
.venv/bin/python scripts/mb_expert_feedback_ppo.py fit --jobs 4
.venv/bin/python scripts/probe_expert_feedback_ppo.py
.venv/bin/python scripts/mb_expert_feedback_ppo.py evaluate --jobs 16
.venv/bin/python scripts/mb_expert_feedback_ppo.py evaluate --search --jobs 16
.venv/bin/python scripts/report_expert_feedback_ppo.py --strong
.venv/bin/python scripts/compare_planner_feedback_weights.py
```
