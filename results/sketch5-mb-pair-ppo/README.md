# Jointly training a doubles battle policy and a command-pair scorer

The highest observed score at 16,384 decisions was 57.3% with pair and heuristic deployment. Under fixed search, adding the pair scorer changed the score by +0.1 percentage points relative to training the same transformer and existing heads alone (paired 95% interval -3.3 to +3.5). The interval includes zero, so this screen leaves the advantage of the added head unresolved.

Both challengers start from Carol’s matching round-2 checkpoint. PPO trains the last actor and critic transformer blocks, the four expert output layers and the base action and value heads. The treatment also trains a rank-24 command-pair interaction conditioned on the policy’s command marginals. The two arms start with identical action probabilities. Both use native BC preview, terminal win/draw/loss, and the same initial rollout batch for each seed. The training league is sampled approximately uniformly by decisions and the loss is weighted to the benchmark mixture. [Locked protocol](protocol.md)

The control has 957,231 trainable parameters. The pair treatment has 990,495. Full checkpoint hashes and paths on Sketch5 are in [checkpoints.json](checkpoints.json).

## Development league

Each score covers 640 full games from preview across 16 roster pairs, both directions, five frozen opponents and four seeds. Draws receive half credit. Percentage-point differences use the same battle seeds, sides and lineups. The paired intervals resample 16 roster pairs 20,000 times, conditional on these four checkpoint seeds. The fixed search uses eight candidates, eight sampled worlds and a three-turn lookahead.

| Training | Deployment | Weighted score | Difference vs parent (pp) | Paired 95% interval (pp) |
|---|---|---:|---:|---:|
| Round 2 | actor | 44.0% | — | — |
| Round 2 | heuristic | 58.9% | — | — |
| control, 16,384 | actor | 43.1% | -0.9 | -4.0 to +2.8 |
| control, 16,384 | heuristic | 57.2% | -1.7 | -4.5 to +0.6 |
| pair, 16,384 | actor | 41.8% | -2.2 | -5.8 to +1.4 |
| pair, 16,384 | heuristic | 57.3% | -1.6 | -4.8 to +1.8 |

### Added effect of learning pair scores

| Decisions | Deployment | Pair minus control (pp) | Paired 95% interval (pp) | By seed 2, 3, 4, 5 (pp) |
|---:|---|---:|---:|---|
| 16,384 | actor | -1.3 | -3.7 to +1.4 | -1.1, -4.4, +0.4, -0.1 |
| 16,384 | heuristic | +0.1 | -3.3 to +3.5 | -2.0, +7.9, -4.1, -1.2 |

No 16k cell passed the prespecified continuation rule, so the run ended at 16,384 decisions.

### Opponents at the last milestone

| Opponent | Weight | Parent actor | Control actor | Pair actor | Parent search | Control search | Pair search |
|---|---:|---:|---:|---:|---:|---:|---:|
| released-bc | 11.7% | 70.3% | 72.7% | 67.2% | 88.3% | 86.7% | 85.9% |
| independent-ppo | 11.7% | 58.6% | 59.4% | 60.2% | 76.6% | 73.4% | 73.4% |
| round2-reference | 11.7% | 43.8% | 46.1% | 46.1% | 65.6% | 66.4% | 64.1% |
| champion-heuristic | 32.5% | 38.3% | 34.4% | 32.8% | 45.3% | 43.8% | 48.4% |
| champion-bc-reply | 32.5% | 35.2% | 34.4% | 33.6% | 53.1% | 50.8% | 47.7% |

### Tactical decisions on separate matchups

For each eligible parent position, two plausible joint orders differ in target or tactical command. Both receive four matched continuations to terminal outcome with the parent playing subsequent moves. Each draw shares the simulator seed and continuation RNG seeds across the two orders. The shortlist exactly reproduces the archived planner at the parent. These outcome estimates can be noisy.

| Decisions | Eligible / scheduled | Strict winners | Parent top 8 | Control top 8 | Pair top 8 | Alternative better | Top 8 for better alternatives, parent / control / pair |
|---:|---:|---:|---:|---:|---:|---:|---|
| 16,384 | 80/80 | 41 | 31 | 32 | 32 | 19 | 9 / 10 / 10 |

At 16,384 decisions, disabling just the pair residual at inference changed the greedy order on 0/80 probe positions and the membership of the planner shortlist on 2/80. This within-checkpoint diagnostic measures whether the learned head affects decisions.

### Team matrix

Both sides use native BC preview to pick four from six. Every development pair plays in both directions against every opponent. Probe matchups use different simulator seeds. The final 16 teams remain reserved. The machine-readable matrix lists the training source pools and counts every actual ordered training pair by arm and seed. [Exact training and evaluation team matrices](team-matrices.json)

| Team A | League opponent roster | Probe opponent roster |
|---|---|---|
| MB449 | MB125 | MB423 |
| MB124 | MB220 | MB316 |
| MB228 | MB52 | MB504 |
| MB194 | MB514 | MB15 |
| MB541 | MB423 | MB299 |
| MB183 | MB316 | MB550 |
| MB432 | MB504 | MB249 |
| MB385 | MB15 | MB39 |
| MB23 | MB299 | MB242 |
| MB2 | MB550 | MB573 |
| MB264 | MB249 | MB439 |
| MB369 | MB39 | MB168 |
| MB289 | MB242 | MB125 |
| MB464 | MB573 | MB220 |
| MB204 | MB439 | MB52 |
| MB458 | MB168 | MB514 |

### Reproduction

Training resumed from its checkpoints after the frozen BC-reply opponent encountered a fainted Magikarp placeholder in simulated continuations. The adapter handles empty targets and fainted roster entries. If the forecast still invents an unidentifiable actor, it invokes the existing planner fallback to the policy prior for that one decision. Both arms use this adapter. Previously completed simulations and updates were retained. The initial manifest is archived in [inputs-before-forecast-repair.json](inputs-before-forecast-repair.json).

Use the environment export from `runs/sketch5-mb-gap-ppo/launch.sh`. Training, frozen-league evaluation, and the independent probe use `scripts/train_mb_pair_ppo.py`, `scripts/eval_mb_pair_ppo.py`, and `scripts/tactical_mb_pair_ppo.py`. The continuation criterion and stage sequence are in `scripts/run_mb_pair_screen.sh`. Detailed score files include per-seed and per-opponent deltas. Each tactical file includes the two orders and all eight terminal outcomes for each eligible position.

All completed stages exited successfully. The forecast fallback log, including retries, recorded 5 training calls and 0 league evaluation calls. [Verification](verification.json)
