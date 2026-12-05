# Can the proposer and final selector learn together?

Both arms trained on the same 256 positions. Across their three possible shortlists, 183 offered a different move within the search margin. We reused the three original common-random outcomes per known move and played 411 extra native continuations for newly exposed moves. Each seed learned exclusively from its own games.

| Policy | Weighted score | Change vs original, points [paired 95%] | Changed shortlist / offers | Final overrides / available |
|---|---:|---:|---:|---:|
| Original joint proposer, search chooses | 64.27% | Reference | 0 / 827 | 0 / 269 |
| Separately fitted heads | 63.54% | -0.73 [-5.52, +4.06] | 145 / 808 | 1 / 256 |
| Jointly fitted proposer only | 63.54% | -0.73 [-5.52, +4.06] | 147 / 807 | 0 / 256 |
| Jointly fitted chooser only | 64.27% | +0.00 [+0.00, +0.00] | 0 / 830 | 1 / 274 |
| Both jointly fitted heads | 63.54% | -0.73 [-5.52, +4.06] | 147 / 810 | 1 / 261 |

The paired effect of optimizing both heads together versus separate optimization was **+0.00 [+0.00, +0.00] points**. The deployment interaction was +0.00 [+0.00, +0.00] points. Its contrast is both heads minus proposer only minus chooser only plus the incumbent.

The initial greedy player reproduced all 128 incumbent game transcripts. The locked decision was no promotion.

[Exact matchups and submitted lineups](team-matrix.md) · [Fitting boards and teams](inputs.json) · [Paired full-game outcomes](selection.json) · [Protocol](protocol.md)
