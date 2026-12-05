# Joint PPO proposals in full games

Each side brings its native behavior-cloned four from team preview. The primary and leaf comparisons share fixtures. The world-weight comparison used a separate set of 64 reciprocal pairings. Each selection score below uses 128 complete games per policy.

| Study | Player | Selection score | Frozen league score [95%] | Difference from six-order incumbent, points [paired 95%] |
|---|---|---:|---:|---:|
| Joint proposals | Incumbent | 62.48% | 63.94% [58.48%, 68.44%] | Reference |
| Joint proposals | Incumbent shortlist, simulated value only | 64.35% | — | — |
| Joint proposals | Original PPO outsiders | 58.67% | — | — |
| Joint proposals | Original PPO outsiders, simulated value only | 66.54% | 65.94% [59.32%, 71.80%] | +2.00 [-2.71, +6.92] |
| Joint proposals | Updated PPO outsiders | 58.67% | — | — |
| Joint proposals | Updated PPO outsiders, simulated value only | 65.73% | — | — |
| Search leaf | Incumbent | 62.48% | 63.94% [58.48%, 68.44%] | Reference |
| Search leaf | Refitted 23 features | 60.21% | — | — |
| Search leaf | Added reserve matchups | 62.56% | — | — |
| World weighting | Incumbent | 56.88% | 63.94% [58.48%, 68.44%] | Reference |
| World weighting | Mean value | 57.85% | — | — |
| World weighting | Learned tail weights | 58.58% | — | — |

## Frozen league breakdown

The 640 fixtures give each opponent 128 games. Each search champion contributes 32.5% of the benchmark. Each of the three other opponents contributes 11⅔%. The confidence intervals resample whole roster pairings, conditional on the four checkpoint seeds.

| Selected player | Opponent | Wins – draws – losses | Score | Changed wins / changed losses vs incumbent |
|---|---|---|---:|---|
| alternatepponoprior | released-bc | 105 – 0 – 23 | 82.03% | 11 / 14 |
| alternatepponoprior | independent-ppo | 102 – 0 – 26 | 79.69% | 17 / 13 |
| alternatepponoprior | round2-reference | 93 – 0 – 35 | 72.66% | 22 / 15 |
| alternatepponoprior | champion-heuristic | 76 – 0 – 52 | 59.38% | 21 / 22 |
| alternatepponoprior | champion-bc-reply | 76 – 0 – 52 | 59.38% | 23 / 17 |

With the three other opponent results fixed, 8 additional wins against each champion on these 128-game rows would bring the weighted screen score to at least 70%. The separate 1,280-game confirmation would still be required.

## What the PPO update contributed

- With the usual policy prior, updating the PPO transformer changed the 128-game score by +0.00 points [+0.00, +0.00]. 0 results improved and 0 worsened.
- With simulated value alone, updating the PPO transformer changed the 128-game score by -0.81 points [-3.25, +1.63]. 1 results improved and 2 worsened.

The branch diagnostic chooses a move on three matched draws and checks it on the other three. That measures whether the candidates contain a useful alternative. To turn that opportunity into wins, the deployed policy has to recognize the alternative from its legal observations and play the rest of the battle.

[Matched branch results](two-slot-coverage.md) · [Exact training boards and teams](boards.json) · [Proposal and leaf selection fixtures](team-matrix.md) · [World-weight selection fixtures](../sketch5-mb-world-risk-ppo/team-matrix.md) · [Frozen league teams, fours and schedules](../sketch5-mb-contextual-reply-learning/team-matrices.json)
