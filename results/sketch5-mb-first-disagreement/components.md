# Which head earned the return?

| Fixed first-trained heads | Held first decision, Δ points [95%] | Full-game score | Full-game Δ vs incumbent, points [95%] | Changed transcripts / 256 |
|---|---:|---:|---:|---:|
| Incumbent search | +0.00 [+0.00, +0.00] | 66.67% | Reference | 0 |
| Proposer alone | -0.24 [-1.58, +0.98] | 67.44% | +0.77 [-1.09, +2.68] | 25 |
| Chooser alone | -0.32 [-0.89, +0.00] | 66.26% | -0.41 [-1.22, +0.00] | 4 |
| Both heads | -0.57 [-2.00, +0.74] | 67.03% | +0.36 [-1.58, +2.31] | 28 |

Across 256 complete games per cell, the shortlist-by-chooser interaction was -0.00 [-0.00, -0.00] percentage points. Enabling both compared with the proposer alone changed the score by -0.41 [-1.22, +0.00] points. Compared with the chooser alone the change was +0.77 [-1.09, +2.68] points.

Across all 192 held games, choosing between the two fallback orders with two rollout seeds per candidate and scoring on a separate seed gained +1.18 [+0.28, +2.25] points. Switching between the incumbent menu's two final orders gained -0.14 [-0.28, -0.03] points. Considering all distinct orders in the four routes gained +1.04 [+0.13, +2.13] points. The incremental gain from opening the second menu over using only the incumbent menu was +1.18 [+0.28, +2.25] points.

These branch comparisons change one decision and then return play to the incumbent. Selection from rollout outcomes is an information diagnostic. The four complete-game cells use only public battle inputs, fixed learned heads and one search per turn.

[Sampling protocol](components-protocol.md) · [Exact team matrix and submitted fours](teams.md) · [Paired outcomes](components.json)
