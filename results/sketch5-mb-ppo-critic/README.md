# Does the PPO critic improve three-turn search?

With the released BC actor and identical ordered lineups, the PPO critic won **7,056 of 8,192 games (86.13%)** against released BC on the 16 held-out teams. The 23-feature model won **7,193 (87.81%)**. The PPO critic’s paired difference was **−1.67 percentage points** (95% interval **−3.92 to +0.56**). The point estimate favors the 23-feature model, and the interval includes zero. [Aggregate results](results.csv) · [Paired games](games.csv.gz)

| Frozen leaf evaluator | Wins / games | Win rate | 95% interval |
| --- | ---: | ---: | ---: |
| 23-feature logistic model | 7,193 / 8,192 | 87.81% | 84.86–90.32% |
| PPO Transformer critic | 7,056 / 8,192 | 86.13% | 83.29–88.67% |

The PPO critic gained one win on seed 3 and lost 49, 52, and 37 wins on seeds 2, 4, and 5, respectively. By assigned learner team, the 23-feature evaluator led on 14 teams, tied on MB147, and trailed by three wins on MB119. Its largest advantage was on MB502, with 405 wins versus 380 in 512 games. In the matched games, only the 23-feature model won 622 times, only the PPO critic won 485 times, both won 6,571 times, and both lost 514 times. [All four seeds and 16 teams](groups.csv)

## What stayed fixed

Every game used the released BC learner actor, released BC opponent, both archived ordered lineups, simulator seat and seed, tactical weights, and the original public opponent model. At each searched position on the critic’s trajectory, both scorers ranked the same shortlist of up to eight BC-proposed joint actions using the same three-turn simulations. The horizon weights, action prior, and exact terminal scores were identical. Both agents took their preferred actions. After a disagreement, later game positions could differ.

The critics chose different actions in **13,189 of 57,241 searched decisions (23.04%)** on the PPO-critic trajectories, with at least one difference in 6,458 games. The simulator generated 457,928 matched worlds. Control replays reproduced the archived 23-feature outcome and turn count in every game. [Decision and replay checks](diagnostics.json)

## PPO value and observation

Each seed used the frozen value encoder and scalar head from its original 262,144-step PPO checkpoint. We applied `(1 + V) / 2` to the predicted discounted return to place it on the same numerical scale as terminal losses, draws and wins. The transformation was fixed before scoring. The learner’s current player observation was copied at each search root. Each branch advanced that copy with learner-visible Showdown events and the learner’s own simulator request before running the critic. A read-only hook retained the original search engine’s transitions. Training fixtures checked native observation parity in both seats, value-head parity for all four checkpoints, and equality of candidate choices and simulated outcomes with the frozen control. [Comparison protocol](protocol.json) · [Leaf scoring implementation](../../scripts/mb_ppo_critic.py)

## Exact evaluation matrix

| Group A | Group B |
| --- | --- |
| MB324, MB542, MB236, MB147, MB119, MB564, MB241, MB178 | MB288, MB502, MB234, MB226, MB276, MB280, MB87, MB436 |

The learner piloted each A team against every B team and then exchanged rosters with the opponent. Four seeds × 64 pairings × two directions × 16 alternating-seat games yielded 8,192 matched pairs. The paired 95% interval uses 4,000 bootstrap replicates over seeds, both roster groups and games within seat, averaging reciprocal directions before resampling. These teams were already used for the preceding actor comparison. [Team sheets and schedule](../sketch5-mb-opponent-search/protocol.json) · [Reference lineups and games](../sketch5-mb-bc-planner/README.md)

To reproduce this evaluation, restore the [frozen planner and benchmark environment](../../docs/vgcbench.md#reproduce-the-final-planner) on Sketch5 and run the following from the repository root.

```sh
.venv/bin/python scripts/eval_mb_ppo_critic.py --jobs 40
.venv/bin/python scripts/report_mb_ppo_critic.py
```
