# Should search account for uncertainty across public worlds?

The learner can emphasize the lower tail of simulated win values when its first proposal is ahead, and the upper tail when behind. The mean-value baseline and learner use the same PPO proposals. Opponent identity and terminal outcomes are absent from the decision inputs.

| Terminal comparison | Boards | Change from mean-value search, points [95%] | Choices changed |
|---|---:|---:|---:|
| Two unused draws on fitting boards | 128 | +0.39 [+0.00, +1.16] | 2.34% |
| All six draws on separate held boards | 32 | +1.62 [+0.00, +4.88] | 6.17% |

| Player | Weighted score on 128 complete games |
|---|---:|
| Frozen six-order policy | 56.88% |
| Outside PPO proposals ranked by mean | 57.85% |
| Outside PPO proposals with learned tail weights | 58.58% |

Against publicrosterensemble, the paired change was +1.71 points [-5.92, +9.50].

Against alternatepponoprior, the paired change was +0.73 points [-1.71, +3.17].

[Exact full-game teams and lineups](team-matrix.md)

[Protocol](protocol.md) · [Fitted tail weights](models.json) · [Branch results](branches.json) · [Full-game decision](selection.json) · [League verification](verified.json)
