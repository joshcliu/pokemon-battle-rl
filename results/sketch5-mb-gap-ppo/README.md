# Weighting planner disagreements by estimated win probability

All training, matched battles, and counterfactual continuations ran on Sketch5. The parent is Carol Li's second-round expert-iteration checkpoint for each of four seeds. We compared a new PPO update with the published parent and the exact outcome-only and equal-weight checkpoints from the previous experiment.

## Results

Weighting disagreements by the planner’s forecast changed which moves PPO adopted. It produced no measurable gain in battle wins on the 16 fresh teams. The search evaluation finished all 512 batches on Sketch5, the launcher recorded status `0`, and the report verified the matched lineups, rosters, seats and simulator seeds.

### Battle wins

The primary test was standalone head-to-head play. Each control played 512 setups twice, swapping policies while preserving the teams, lineups and random seed. All three adjusted intervals include 50%. [Direct results](direct.json) · [Paired games](games-direct.csv.gz)

| Opponent | Weighted policy W–L | Win rate | Adjusted 98.33% interval |
| --- | ---: | ---: | ---: |
| Carol’s round 2 | 506–518 | 49.41% | 46.29–52.54% |
| Outcome-only PPO | 505–519 | 49.32% | 46.29–52.64% |
| Equal-weight PPO | 511–513 | 49.90% | 47.85–52.18% |

Against the released VGC-Bench behavior-cloned opponent, weighting cost two wins relative to equal weighting with the actor alone (−0.10 percentage points, paired 95% interval −1.76 to +1.27). With three-turn search, the two policies each won 845 games. Ten paired games flipped in each direction (0.00 points, −1.66 to +1.66). Intervals are conditional on the four model seeds. [Common-opponent contrasts](summary.json) · [Standalone games](games-greedy.csv.gz) · [Search games](games-search.csv.gz)

| Our battle policy | Standalone wins / 2,048 | Three-turn search wins / 1,024 |
| --- | ---: | ---: |
| Carol’s round 2 | 1,409 (68.80%) | 850 (83.01%) |
| Outcome-only PPO | 1,419 (69.29%) | 849 (82.91%) |
| Equal-weight PPO | 1,410 (68.85%) | 845 (82.52%) |
| Forecast-weighted PPO | 1,408 (68.75%) | 845 (82.52%) |

The fresh evaluation crossed all eight teams in each pool, in both roster assignments, for seeds 2, 3, 4 and 5. Pool A contained MB449, MB124, MB228, MB194, MB541, MB183, MB432 and MB385. Pool B contained MB168, MB125, MB220, MB52, MB514, MB423, MB316 and MB504. Both sides used native BC team preview. [Exact roster files and hashes](rosters.json)

### Did large forecasts identify consequential moves?

Both updates used the same 3,200 training disagreements. On 479 held-out disagreements, the weighted actor adopted 31 planner moves versus 23 for equal weighting. In the 119 positions above the training upper-quartile threshold, it adopted 10 versus 6. That increased the share of total *forecast* gain attached to adopted moves from 3.78% to 6.08%. On 714 positions where Carol and the planner already agreed, the weighted actor retained 681 of those moves versus 684 for equal weighting. [Move-adoption diagnostics](summary.json)

| Held-out disagreement group | Positions | Mean forecast gain | Realized terminal-score gain (95% interval) |
| --- | ---: | ---: | ---: |
| Largest forecast gaps | 119 | +23.81 points | +5.04 points (−7.41 to +16.81) |
| Remaining gaps | 360 | +7.56 points | +1.67 points (−3.16 to +6.74) |

The realized difference between groups was **+3.38 points (95% interval −10.52 to +16.70)**. The observed ordering went in the predicted direction, but the data leave open which group gained more. Each move got one sampled continuation from the same position, with Carol’s frozen greedy actor finishing against released BC. These probes used training-pool rosters. They give a noisy check on the planner’s rankings under that continuation policy. [Branch results](branches.json) · [Paired continuations](branches.csv.gz)

### Next test for sparse terminal rewards

The current experiment held terminal rewards and GAE fixed and varied only the imitation loss. The 1,024 training battles included 689 wins and 335 losses. Only 10.18% of 10,057 decisions had a nonzero reward. Wins were frequent enough to train on, but a terminal result gives an early switch or Protect little direct feedback. In the earlier Sun-team experiment against scripted opponents, damage-only training led win/loss by 6.69 points at 16,384 decisions, by 0.38 at 65,536, and trailed by 5.44 at 262,144. In the separate M-B ablation, adding knockout feedback gained 0.73 points over terminal-only PPO (95% interval −4.88 to +6.64). [Reward counts](training-rewards.json) · [Damage learning curves](../sketch5-long-rewards/README.md) · [M-B HP and knockout ablation](../sketch5-mb-reward-factorial/README.md)

Start three matched PPO runs from each of Carol’s four round-2 checkpoints. (1) Use terminal win/draw/loss alone. (2) Keep that reward and add `γΦ(next) − Φ(now)` per decision. (3) Use terminal rewards and give only the critic the same frozen Φ estimate as a baseline input. Fit Φ to terminal outcomes using the acting player’s observable battle prefixes from training teams, validate calibration on separate battles, and freeze it before PPO. Use terminal-reward units, γ = 0.99 and Φ = 0 at true terminals. The shaping terms then telescope to a fixed offset for a given starting state. Record the critic initialization and scale in each arm. Subtracting Φ from the terminal-reward critic gives a shaped critic with identical temporal-difference errors. [Sparse-reward review and primary papers](sparse-rewards.md)

Turn imitation off in all three arms. Match training opponents, roster schedules, simulator seeds, native BC preview, interaction budgets and PPO settings. Pre-register standalone win rates at 16,384, 65,536 and 262,144 decisions, with the first checkpoint testing learning speed and the last testing whether any gain persists. Use a newly locked roster pool, mirrored head-to-head games and paired games against released BC. Report roster-paired intervals and per-seed results. A gain shared by the shaped and critic-only arms would also be consistent with a better value baseline.

## Experiment

For each original disagreement, we replayed the recorded battle and asked the frozen planner to evaluate its preferred move and the parent's move in the same forecast. The three-turn forecast aggregates estimated win probabilities with horizon weights of 0.45, 0.30 and 0.25. We used the positive difference between those two estimates, before the planner's move-prior adjustment, and divided it by the checkpoint's mean training gap. The mean auxiliary weight remained 1. Both models saw the same terminal rewards, actions, action masks, training boards, learning rate, shuffle orders and optimization budget. At all four seeds, running the all-ones control from its published round-2 weights exactly reproduced the archived equal-weight model tensors. The outcome-only controls also matched.

The previous 1,024 training and 128 probe games were reused. The new 16-team arena was selected prospectively after excluding 148 earlier rosters. Each team shares at most three species with any excluded team or another new team. We found no earlier appearance of these team IDs in the project's result tables, reports, manifests or game logs. Freshness refers to our project history, not the pretrained behavior-cloned opponent's training set.

The primary test plays the standalone weighted policy against each control. The two policies change sides on each paired fixture while retaining starting lineups and the simulator seed. We report 20,000-draw crossed-roster bootstrap intervals conditional on the four checkpoint seeds. The adjusted 98.33% intervals account for all three direct comparisons. Secondary evaluations play the same four actors against the released behavior-cloned opponent with and without search. Shared lineups and starting conditions are checked for every game. A separate diagnostic compares the two moves on held-out positions followed by the same frozen greedy policy. It has only one sampled continuation per move per position.

[Locked design](protocol.md) · [Roster selection and hashes](rosters.json) · [Forecast validation design](gap-check.md) · [Research on sparse and delayed rewards](sparse-rewards.md)

## Reproduction on Sketch5

Run from the project containing the previous disagreement-study trajectories and frozen controls. The study driver verifies the identity of every stored board, terminal outcome, and recommended command during replay.

```sh
export PATH="$PWD/.cache/node-runtime/node_modules/.bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source:$PWD/scripts"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
node scripts/lock_mb_gap_ppo.cjs
.venv/bin/python scripts/mb_gap_ppo.py replay --jobs 40
.venv/bin/python scripts/mb_gap_ppo.py fit --jobs 4
.venv/bin/python scripts/direct_mb_gap_ppo.py play --jobs 18
.venv/bin/python scripts/direct_mb_gap_ppo.py report
.venv/bin/python scripts/mb_gap_ppo.py standalone --jobs 24
.venv/bin/python scripts/mb_gap_ppo.py search --jobs 52
.venv/bin/python scripts/check_mb_gap_branches.py check --jobs 12
.venv/bin/python scripts/check_mb_gap_branches.py report
.venv/bin/python scripts/report_mb_gap_ppo.py
```
