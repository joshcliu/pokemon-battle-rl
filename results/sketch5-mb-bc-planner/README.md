# Does PPO fine-tuning improve the three-turn planner?

Replacing the PPO-tuned learner actor with the original VGC-Bench behavior-cloned (BC) actor gained **224 wins in 8,192 paired games** against released BC. The estimated gain was **2.73 percentage points** (paired 95% interval **+0.07 to +5.44**). This follow-up reuses the final 16-team test after its original score was known.

| Learner in the same preview and three-turn planner | Wins / games | Win rate | 95% interval |
| --- | ---: | ---: | ---: |
| Released BC actor | 7,193 / 8,192 | 87.81% | 84.86–90.32% |
| PPO-tuned actor | 6,969 / 8,192 | 85.07% | 81.86–87.85% |

BC gained 59, 61, 50 and 54 wins across seeds 2–5, each over 2,048 games. It won more games on 14 learner teams and tied on two. In 944 paired games only BC won, in 720 only PPO won, in 6,249 both won, and in 279 both lost. [Per-team scores](per-team.csv) · [Intervals](results.csv) · [Paired games](games.csv.gz)

## What changed

We used the original BC actor to propose moves in the initial 64-game preview search, its 132-game refinement and the live three-turn search. Each arm picked its own four. We regenerated the BC preview caches and verified 196 simulations for each of 512 seed–matchup combinations. All 8,192 new games used simulated worlds during battle. The opponent’s ordered lineup, seat, rosters and simulator seed matched the archived PPO game in every pair.

Both arms used the same opponent model, simulator, tactical weights, lineup regression and position-value model. Those auxiliary weights came from earlier work with PPO-trained pilots. The comparison measures the effect of replacing the actor in this existing system. The control arm reuses the same released BC network across all four seeds, with the corresponding seed-specific auxiliary weights. The paired interval uses our original crossed bootstrap over seeds, both roster axes and replicates within simulator seat. [Comparison protocol](protocol.json) · [Frozen planner](../sketch5-mb-opponent-search/confirmation/candidate.json)

The ordered lineup changed in 405 of 512 comparisons. On 401, the lead pair or reserve pair changed. On 332, the set of four Pokémon changed. In a post hoc comparison, BC gained 3 wins when the ordered lineup matched (1,493 versus 1,490 out of 1,712 games) and 221 when it differed (5,700 versus 5,479 out of 6,480). The battle actor also changed in both groups, so attributing those 221 wins to preview alone would require a controlled lineup swap. [Lineup counts](diagnostics.json)

## Exact evaluation matrix

| Group A | Group B |
| --- | --- |
| MB324, MB542, MB236, MB147, MB119, MB564, MB241, MB178 | MB288, MB502, MB234, MB226, MB276, MB280, MB87, MB436 |

Each learner piloted every A team against released BC on every B team, then assignments reversed. Four auxiliary seeds × 64 pairings × two directions × 16 games yielded 8,192 games per method. The opponent used its native BC preview and battle policy throughout. This actor ablation added no training games. [Full protocol and team sources](../sketch5-mb-opponent-search/protocol.json)

## Reproduction

In the [configured Sketch5 environment](../../docs/vgcbench.md#reproduce-the-final-planner), run the evaluator and report from the repository root.

```sh
.venv/bin/python scripts/eval_mb_bc_planner.py --jobs 32
.venv/bin/python scripts/report_mb_bc_planner.py
```

The evaluator checks the released actor against the original logits and verifies the archived controls before scoring. The report pairs the 512 batches with the original tournament games. The SHA-256 of the published paired game archive is recorded in [diagnostics.json](diagnostics.json).
