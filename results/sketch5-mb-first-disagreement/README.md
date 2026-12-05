# Training on the first move pair a challenger would change

Among 1,024 complete training-roster games, 374 had an actual disagreement. The first and uniform samplers selected different turns in 40 games. Each sampler received exactly 4,488 terminal games of feedback. Reuse across shared positions reduced actual simulation to 4,968 endings. Both learned heads choose from the same original and challenger proposals and commands. Each deployed policy runs one eight-candidate, eight-world, three-turn search.

| Policy | Gain on first held disagreements, points [95%] | Gain on uniform held disagreements, points [95%] | First 128 | Second 128 | Pooled full-game score | Change vs ordinary search, points [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent search | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 68.42% | 64.92% | 66.67% | Reference |
| Ungated joint PPO | -0.18 [-2.64, +2.18] | +0.24 [-2.03, +2.38] | 67.35% | 67.19% | 67.27% | +0.60 [-3.95, +4.99] |
| Uniform-disagreement training | -0.05 [-1.75, +1.55] | -0.41 [-2.07, +1.11] | 65.98% | 64.92% | 65.45% | -1.22 [-4.06, +1.54] |
| First-disagreement training | -0.57 [-1.98, +0.75] | -0.03 [-1.41, +1.34] | 69.15% | 64.92% | 67.03% | +0.36 [-1.58, +2.31] |

The directly paired effect of first versus uniform training was +1.58 [-0.81, +4.06] points. The 192 blind games had 86 disagreements, with 1164 terminal continuations across both samplers. A game without a differing action contributes zero to each single-decision gain. All 256 full games use reciprocal matchups and native BC preview.

| Training sampler | Proposer fitting boards | Chooser fitting boards | Proposer targets changed by cross-fitted chooser | Accepted alternative shortlists / offered | Accepted final overrides / offered |
|---|---:|---:|---:|---:|---:|
| Uniform-disagreement training | 329 | 63 | 3 | 118 / 351 | 9 / 20 |
| First-disagreement training | 332 | 61 | 3 | 110 / 343 | 3 / 21 |

The registered promotion decision was **no candidate advanced**. The replay collector reproduced 40 previously completed full-game transcripts.

| Opponent | Incumbent | Ungated PPO | Uniform | First |
|---|---:|---:|---:|---:|
| champion-bc-reply | 58.75% | 58.75% | 58.75% | 61.25% |
| champion-heuristic | 60.00% | 56.25% | 56.25% | 57.50% |
| independent-ppo | 84.38% | 90.62% | 84.38% | 84.38% |
| released-bc | 87.50% | 90.62% | 87.50% | 87.50% |
| round2-reference | 68.75% | 75.00% | 68.75% | 71.88% |

[Registered protocol](protocol.md) · [All rosters and submitted fours](teams.md) · [Held choices](held.json) · [Full-game comparisons](selection.json)
