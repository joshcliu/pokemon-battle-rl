# Improving the standalone PPO battle actor

We started from the four 262,144-step PPO checkpoints (seeds 2–5). Each checkpoint has a width-256 battle transformer and four residual experts with top-two routing. The experiment asks whether the existing actor can learn some of the three-turn planner's decisions and win more games when it plays on its own.

The fine-tuned actor won **1,273 of 2,048 games (62.16%)**, up from **1,244 (60.74%)**. It gained 29 wins, or **1.42 percentage points** (paired 95% interval **−4.54 to +7.23**). It gained wins on eight of the 12 learner rosters. Across paired games, the update turned 311 losses into wins and 282 wins into losses. The interval leaves substantial uncertainty about whether the gain generalizes. The final 16-team benchmark was reserved for a separate evaluation.

| Standalone battle actor | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
| --- | ---: | ---: | ---: | ---: |
| Original PPO | 62.89% | 61.72% | 59.77% | 58.59% |
| After search distillation | 63.09% | 62.70% | 63.48% | 59.38% |

## Training

Each original actor played 48 games against the released VGC-Bench behavior-cloned (BC) opponent on the training rosters. Both players used native BC preview. The PPO actor chose its most probable legal joint command each turn. On the same board, the three-turn planner proposed a move using its released BC actor and its 23-feature position evaluator. We recorded its choice wherever it evaluated at least two simulated worlds. Each training game continued along the PPO actor's trajectory.

All four actors learned from the same pooled examples. We assigned every eighth game from each source actor to a diagnostic split before fitting. Starting separately from each original checkpoint, we ran six epochs of supervised fine-tuning with Adam (learning rate 0.00005, batch size 32). The loss is the negative log probability of the teacher's joint command plus a KL penalty with coefficient 0.5. The penalty anchors each active Pokémon's action distribution to its original PPO actor, conditioning the second command on the teacher's first. Only the actor receives gradients. We used the sixth epoch for every seed. [Exact training games](training-matchups.csv) · [Implementation](../../scripts/mb_actor_distillation.py)

The 192 games covered all 48 training rosters and produced 1,638 training decisions and 254 decisions from 24 separate diagnostic games. On those 254 turns, all four models assigned more probability to the planner's choices on average. Their mean negative log probability fell from 3.80–4.16 before fine-tuning to 2.64–2.77 afterward. [Seed 2](fit-2.csv) · [Seed 3](fit-3.csv) · [Seed 4](fit-4.csv) · [Seed 5](fit-5.csv)

## Battle evaluation

| Development group A | Development group B |
| --- | --- |
| MB566, MB482, MB561, MB296 | MB252, MB475, MB380, MB140, MB330, MB291, MB549, MB463 |

Every A team played every B team in both directions. The learner and the released BC opponent both used native BC preview. We paired each tuned actor with the archived original using the same ordered fours, simulator seed, seat, and opponent policy. Each actor picked its most probable legal joint command throughout evaluation. Four seeds × 32 roster pairs × two directions × eight games gave 2,048 games per method. The interval for the paired difference resamples training seeds, both roster groups, and games within simulator seat. These are the project's development teams. [Per-game results](paired-games.csv) · [Win rates and intervals](summary.csv)
