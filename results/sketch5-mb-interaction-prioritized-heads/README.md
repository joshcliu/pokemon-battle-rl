# Does sampling for both stages improve jointly trained policies?

On 64 matched pilot games, the sampler found a turn with an interaction in 58. Nonzero three-draw conditional outcome differences appeared in 16 sampled games versus 4 originally. The preregistered decision was to train. [Sampling pilot](../sketch5-mb-joint-decision-sampling/README.md)

Each player trained on one board from each of the same 256 games. The interaction sampler replaced 229 boards or retained the same turn if it served both criteria. The collection used 1647 extra native terminal continuations and preserved the matched three-draw estimate for each distinct action. The new players used the exact original optimizer and priors.

| Player | Weighted score | Changed shortlist / offers | Final overrides / available |
|---|---:|---:|---:|
| Original proposer and search | 70.52% | 0 / 833 | 0 / 283 |
| Previous jointly trained heads | 72.23% | 179 / 833 | 2 / 273 |
| New turns, separate training | 69.71% | 131 / 825 | 1 / 278 |
| New turns, joint proposer alone | 68.17% | 135 / 826 | 0 / 276 |
| New turns, both jointly trained heads | 68.98% | 137 / 827 | 3 / 274 |

| Paired full-game effect | Change, points [95%] |
|---|---:|
| New vs original training sampler | -3.25 [-9.67, +3.00] |
| Joint vs separate objective on new turns | -0.73 [-2.19, +0.00] |
| Adding final authority to the new joint proposer | +0.81 [+0.00, +2.44] |
| New joint player vs original proposer and search | -1.54 [-5.69, +2.52] |

The locked selection decision was no challenger advanced.

[Exact validation teams and native fours](team-matrix.md) · [Fitting games and sampling choice](boards.json) · [Paired results](selection.json)

[Locked protocol](protocol.md)
