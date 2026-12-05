# Can both heads learn from every physical order in the search menu?

Each variant trained on the same 64 first disagreements and three native outcomes per distinct move. The chooser received labels on 64 boards. The proposer received labels on 55. Training it on the cross-fitted chooser's move changed 7 terminal targets. Every deployed decision uses at most one eight-order search.

| Policy | Roster-excluded single-turn gain, points [95%] | First 128 | Second 128 | Full-game score | Change vs ordinary search, points [95%] | Changed searched moves / eligible turns |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary search | +0.00 [+0.00, +0.00] | 68.42% | 64.92% | 66.67% | Reference | 0 / 0 |
| All-order chooser on original menu | -2.65 [-5.36, -0.54] | 68.81% | 59.31% | 64.06% | -2.60 [-8.00, +2.87] | 388 / 1694 |
| Independent proposer and chooser | -1.19 [-4.99, +2.49] | 67.92% | 59.23% | 63.57% | -3.09 [-8.66, +2.47] | 379 / 1688 |
| Proposer trained on chooser returns | -3.19 [-6.44, -0.43] | 67.27% | 58.50% | 62.89% | -3.78 [-9.43, +1.82] | 386 / 1691 |

Joint versus independent training changed the full-game score by -0.69 [-2.68, +1.34] percentage points. The registered promotion decision was **no candidate advanced**.

[Training protocol](protocol.md) · [Exact training pairings and native fours](inputs.json) · [All evaluation pairings and submitted fours](../sketch5-mb-first-disagreement/teams.md) · [Matched outcomes](selection.json)
