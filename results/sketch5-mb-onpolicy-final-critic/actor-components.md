# Which part of the learned policy changes the executed joint order?

All policies score the same three searched alternatives on the fixed slot-averaged player's held-out native trajectories. The public head uses ten search features for each move. The transformer correction comes from fine-tuning the last encoder block and the joint-command head. Both isolated components inherit the initial simulated score.

| Scoring rule | Different from original search | Different from full shared PPO | Mean probability shift from shared PPO (TV) |
|---|---:|---:|---:|
| search | 0 / 940 | 214 / 940 | 0.0401 |
| detached | 212 / 940 | 3 / 940 | 0.0004 |
| shared | 214 / 940 | 0 / 940 | 0.0000 |
| public | 195 / 940 | 130 / 940 | 0.0247 |
| transformer | 184 / 940 | 146 / 940 | 0.0297 |
| capped | 214 / 940 | 0 / 940 | 0.0001 |
| projected | 214 / 940 | 0 / 940 | 0.0001 |

Of 128 matched fixtures against common opponents, the two original learners produced identical full transcripts on 126 and the same terminal result on 128. An action count on the fixed trajectories measures a change in choices. The independent full-game experiments measure the win effect.

[All board-level action indices, change magnitudes and native fours](actor-components.json) · [Full PPO results](README.md) · [Value-gradient interventions](../sketch5-mb-actor-first-joint-ppo/README.md)
