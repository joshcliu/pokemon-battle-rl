# How much final authority should the learned heads get?

Four fixed players each completed 128 native games on 64 new reciprocal team pairs. The same reviewed transformer checkpoints supplied the initial move prior. Both proposal heads were frozen before this replication.

| Player | Weighted score | Paired change vs incumbent, points [95%] |
|---|---:|---:|
| Corrected incumbent | 60.29% | Reference |
| Separate proposer, search chooses | 61.83% | +1.54 [-4.79, +7.79] |
| Joint proposer, search chooses | 62.65% | +2.35 [-3.42, +8.52] |
| Joint proposer with search-constrained chooser | 61.92% | +1.62 [-4.62, +7.96] |

With search choosing the final move, joint versus separate training changed score by +0.81 [-2.44, +4.06] points. Allowing the constrained chooser to act changed score by -0.73 [-3.25, +1.71] points relative to the same jointly trained proposer. Search accepted 28 of 251 attempted physical changes.

Selected for the frozen league: jointproposerwithsearch.
Frozen score over 640 games: 70.59%.
Separate score over 1,280 games: 66.03%.

[Each roster and native four](team-matrix.md) · [Paired results](selection.json) · [Protocol](protocol.md)
