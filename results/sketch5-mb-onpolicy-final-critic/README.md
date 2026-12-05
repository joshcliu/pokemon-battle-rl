# Training the final joint choice from full-game trajectories

Each learner played 192 fitting games per seed across three on-policy PPO updates. The first 64 games per seed were identical for both learners. Together they used 1,280 full training games. The greedy starting policy reproduced all five checked full-game transcripts.

| Player | Weighted score on 128 new games | Change from fixed policy, points [paired 95%] | Changed / eligible turns |
|---|---:|---:|---:|
| Fixed slot-averaged policy | 70.52% | Reference | Reference |
| PPO with detached value features | 69.71% | -0.81 [-7.15, +5.69] | 265 / 970 |
| PPO with shared actor and value gradients | 69.71% | -0.81 [-7.15, +5.69] | 265 / 968 |

Sharing the critic gradient changed full-game score by +0.00 points [+0.00, +0.00] versus detaching it. The two policies split 0 fixtures, with 0 favoring joint training.

| Learner | Update | Full games | Executed policy decisions | Training score | KL after update | Critic MSE before → after |
|---|---:|---:|---:|---:|---:|---:|
| PPO with detached value features | 1 | 256 | 1888 | 62.89% | 0.0020 | 0.125 → 0.064 |
| PPO with detached value features | 2 | 256 | 1894 | 60.16% | 0.0037 | 0.119 → 0.066 |
| PPO with detached value features | 3 | 256 | 1939 | 62.89% | 0.0043 | 0.117 → 0.062 |
| PPO with shared actor and value gradients | 1 | 256 | 1888 | 62.89% | 0.0020 | 0.125 → 0.063 |
| PPO with shared actor and value gradients | 2 | 256 | 1894 | 60.16% | 0.0037 | 0.119 → 0.065 |
| PPO with shared actor and value gradients | 3 | 256 | 1939 | 62.89% | 0.0042 | 0.117 → 0.061 |

The eligibility counter in the initial log combined proposal-averaging checks with final PPO decisions. Independent replays reproduced all 256 trained-policy transcripts and counted each final decision once. [Verified execution counts](execution-counts.json)

Neither learner cleared the one-point promotion threshold on fresh full games.

[Protocol](protocol.md) · [All fitting episodes, teams, fours and returns](training.json) · [Selection team matrix](team-matrix.md) · [Matched outcomes](selection.json) · [Initial parity](parity.json) · [League verification](verified.json)
