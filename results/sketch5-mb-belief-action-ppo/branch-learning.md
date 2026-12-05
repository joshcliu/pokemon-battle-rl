# What PPO changed in the choice of the two allied moves

All checkpoints were tested on the same 64 held-out boards from 40 fixtures against the two frozen champions. On each board, four commands have eight matched continuations to the end of battle. The incumbent played after the first command. For this diagnostic, each policy chose among those four commands. The full-game evaluation uses the usual eight candidates.

| PPO update | Terminal PPO gain | Belief PPO gain | Paired belief PPO gain |
|---:|---:|---:|---:|
| 1 | +0.07 pp | +0.07 pp | +0.10 pp |
| 2 | +0.21 pp | +0.17 pp | +0.07 pp |
| 3 | +0.16 pp | +0.18 pp | +0.20 pp |
| 4 | +0.01 pp | -0.08 pp | +0.11 pp |

| Final checkpoint | Greedy moves changed | Greedy branch gain, points [95%] | Probability mass moved | Mass moved by masking the reply embedding |
|---|---:|---:|---:|---:|
| Terminal PPO | 13.8% | -1.88 [-4.38, +0.00] | 9.48% | 0.00% |
| Belief PPO | 13.8% | -2.03 [-4.38, -0.16] | 11.00% | 0.28% |
| Paired belief PPO | 12.5% | -0.31 [-0.78, +0.00] | 10.43% | 0.28% |

The learning curve measures expected win credit under the sampled action probabilities. Greedy gain uses the deployed decision rule. Masking sets only the expected opposing-command embedding to zero while preserving the board, candidate orders, scores and checkpoint. This measures sensitivity to that input. The paired intervals resample whole fixtures within champion and condition on these eight observed draws.

[Full-game results](README.md) · [All action probabilities, teams, lineups and terminal outcomes](branch-learning/)
