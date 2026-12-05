# Public move order as evidence about opposing speed

The predictor used only completed public moves to update its beliefs. Each scored move order was predicted before it entered the posterior. Losses were averaged within games, then weighted by the five league opponents. Lower Brier loss means a better probability for the order actually observed.

| Team split and comparisons | Games with evidence | Comparisons | Initial Brier | Updated Brier | Change [paired 95%] |
|---|---:|---:|---:|---:|---:|
| fitting, all | 127 | 300 | 0.0504 | 0.0493 | -0.0011 [-0.0028, +0.0000] |
| fitting, informed | 29 | 64 | 0.0352 | 0.0280 | -0.0072 [-0.0186, +0.0000] |
| fitting, split | 18 | 26 | 0.2580 | 0.2476 | -0.0104 [-0.0203, -0.0048] |
| held, all | 29 | 69 | 0.0687 | 0.0687 | +0.0000 [+0.0000, +0.0000] |
| held, informed | 5 | 12 | — | — | — |
| held, split | 6 | 7 | — | — | — |

Full-game posterior-sampling decision: **stop**. Games with no clean equal-priority comparison contribute to the coverage denominator of 320 fitting and 80 held-out games.

[Locked protocol](protocol.md) · [All visible moves, forecasts and exact matchups](observations.json)
