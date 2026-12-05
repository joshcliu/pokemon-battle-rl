# Controlling the critic update in joint PPO

All four ordinary third-update checkpoints were reproduced from the original 256 on-policy games. The largest absolute parameter difference was 0. Both interventions reused the same decisions, sampled actions, advantages, terminal returns and minibatches. Each policy then played 128 fresh full games.

| PPO policy | Weighted score | Difference from ordinary PPO, points [paired 95%] | Shortened critic gradient / minibatches | Projected / minibatches |
|---|---:|---:|---:|---:|
| Fixed slot-averaged policy | 63.54% | — | — | — |
| Ordinary shared actor–critic | 68.33% | — | — | — |
| Cap critic norm at actor norm | 68.33% | +0.00 [+0.00, +0.00] | 163 / 186 | 0 / 186 |
| Cap and remove opposing critic component | 68.33% | +0.00 [+0.00, +0.00] | 163 / 186 | 93 / 186 |

Adding projection after controlling the value-gradient norm changed score by +0.00 points [+0.00, +0.00].

Neither changed update exceeded both fixed controls by the prespecified one point.

[Protocol and literature](protocol.md) · [Source gradient measurements](../sketch5-mb-onpolicy-final-critic/gradient-audit.md) · [All four choices, teams, native fours and outcomes](selection.json) · [Team matrix](team-matrix.md) · [League verification](verified.json)
