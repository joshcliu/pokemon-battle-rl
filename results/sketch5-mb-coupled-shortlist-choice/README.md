# Does the proposer learn to offer moves the final policy can use?

The proposer keeps two of six PPO move pairs. The chooser keeps the resulting search decision or plays one of those two alternatives. Separate training holds the other head at its initial probability distribution while calculating each update. Joint training gives a shortlist credit for the actual learned chooser's expected win score. Both fit the same 128 boards with four common random draws per move. The PPO transformer and BC preview stayed frozen.

| Policy | Weighted full games | Paired change vs corrected search, points [95%] | Shortlists changed / requests | Physical final overrides / chooser requests |
|---|---:|---:|---:|---:|
| Corrected search incumbent | 66.15% | Reference | 0 / 0 | 0 / 0 |
| Separate proposer, incumbent chooses | 68.33% | +2.19 [-4.31, +8.69] | 419 / 868 | 0 / 0 |
| Separately trained heads | 50.40% | -15.75 [-24.44, -6.98] | 441 / 956 | 265 / 948 |
| Jointly trained heads | 46.90% | -19.25 [-28.67, -10.06] | 412 / 922 | 255 / 918 |

Coupling changed full-game score by -3.50 [-12.19, +5.10] points versus separate training. It improved 15 results and worsened 19 on the identical fixtures.

Promoted to the frozen 640-game league: none.

[Exact teams and native fours](team-matrix.md) · [Prospective protocol](protocol.md) · [Paired outcomes](selection.json) · [Frozen verification](verified.json)
