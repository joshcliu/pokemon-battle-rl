# Why did or didn’t the conditional head change the final move?

The fitted weights and native return labels are fixed. Greedy play overrides search when the learned probability exceeds 0.5, starting from a 0.30 prior. Soft policy evaluation integrates the learned proposer and chooser probabilities over every measured outcome on the board.

| Boards | Number | Any shortlist permitted an override | Nonzero mean terminal difference on any eligible shortlist | Jointly chosen shortlist permitted an override | Greedy overrides | Neutral-prior overrides | Joint and separate picked the same physical move |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fitting | 256 | 94 | 25 | 62 | 2 | 33 | 251 |
| Held | 80 | 30 | 6 | 14 | 0 | 3 | 80 |

| Held-board comparison | Weighted terminal difference, points [95%] |
|---|---:|
| Sample both jointly trained heads vs both separately trained heads | +0.03 [-0.09, +0.14] |
| Greedy chooser with 0.50 initial override prior vs deployed 0.30 prior | +0.00 [+0.00, +0.00] |

The neutral-prior comparison is an exploratory decoding diagnostic proposed after seeing the held-turn result. It uses the original joint proposer's fitted shortlist for each board in this experiment. It had no role in full-game selection. [Full-game factorial](README.md) · [Preselected held-turn interventions](held-turns.md)
