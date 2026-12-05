# Which decision offers recoverable terminal win score?

The diagnostic chooses a move using three native game endings from the same position, then scores it using the other three. All 20 splits contribute equally. Each position has three possible eight-command shortlists. Full-game promotion uses the separate deployed players.

| Available choices | Median distinct physical moves on eligible positions | Gain per scheduled game, points [95%] |
|---|---:|---:|
| Search fallback | 1 | +0.00 [+0.00, +0.00] |
| Change shortlist | 1 | +0.69 [-0.68, +2.38] |
| Change final move | 3 | +2.20 [-0.31, +5.11] |
| Change either or both | 4 | +3.47 [+0.55, +6.75] |

Allowing both decisions gained +2.78 [+0.08, +5.88] points over shortlist changes alone and +1.27 [-0.23, +3.08] over final-move changes alone. These paired intervals resample complete positions within opponent.

| Seed | Fallback | Shortlist | Final move | Both |
|---:|---:|---:|---:|---:|
| 2 | +0.00 | +1.31 | +1.39 | +3.25 |
| 3 | +0.00 | -0.29 | +0.87 | +3.01 |
| 4 | +0.00 | +2.79 | +1.80 | +3.42 |
| 5 | +0.00 | -1.05 | +4.73 | +4.19 |

[Registration](diagnostic-protocol.md) · [Per-position choices and gains](opportunity.json) · [Deployed policies and full games](README.md)
