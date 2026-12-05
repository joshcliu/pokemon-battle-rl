# Does joint PPO work better after the opening?

The original all-turn fit reproduced its coefficients. The late-only fit used 325 of 512 boards, including 96 positions with three measured shortlists. It used the same initialization, number of updates, optimizer, normalization and upper budget on search. Both gated players used ordinary search through turn two.

| Player | Single-turn gain on reused positions, points [95%] | First 128 | Second 128 | Pooled | Change vs ordinary search, points [95%] |
|---|---:|---:|---:|---:|---:|
| Ordinary search | +0.00 [+0.00, +0.00] | 70.52% | 63.54% | 67.03% | Reference |
| Joint PPO throughout | +1.35 [+0.00, +3.10] | 72.15% | 62.65% | 67.40% | +0.36 [-2.93, +3.61] |
| All-turn fit, after turn two | +0.77 [+0.00, +1.93] | 71.33% | 58.67% | 65.00% | -2.03 [-4.47, +0.00] |
| Late-only fit, after turn two | +0.00 [+0.00, +0.00] | 68.90% | 63.54% | 66.22% | -0.81 [-2.44, +0.41] |

Keeping the opening fixed changed the all-turn learner's score by -2.40 [-5.56, +0.81] points. With the deployment rule fixed, fitting on late positions only changed the score by +1.22 [-1.22, +3.66] points. The full-game panel used 128 fresh reciprocal roster pairs. The single-turn diagnostic reused the earlier positions.

The registered promotion decision was **no candidate advanced**.

| Opponent | Ordinary | Always | Original fit late | Late fit late |
|---|---:|---:|---:|---:|
| champion-bc-reply | 62.50% | 58.75% | 60.00% | 63.75% |
| champion-heuristic | 56.25% | 60.00% | 52.50% | 52.50% |
| independent-ppo | 81.25% | 84.38% | 81.25% | 81.25% |
| released-bc | 90.62% | 90.62% | 90.62% | 90.62% |
| round2-reference | 71.88% | 71.88% | 71.88% | 71.88% |

[Registered design](protocol.md) · [All teams, seeds and native fours](teams.md) · [Paired score comparisons](selection.json) · [Previous first-change replay intervention](../sketch5-mb-physical-joint-ppo/components.md)
