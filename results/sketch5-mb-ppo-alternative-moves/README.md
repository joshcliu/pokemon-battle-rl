# PPO proposals outside the original eight joint commands

Each sampled board came from a fresh full game played by the frozen six-order incumbent. We obtained 128 fitting boards and 32 roster-disjoint validation boards. We played 6,660 matched terminal continuations across the incumbent move, its two tail slots and four distinct outside proposals. Five full control transcripts and all their searched values reproduced the original planner.

| Policy | Weighted score on 128 full games | Difference vs incumbent, points [paired 95%] | New proposals played / turns offered |
|---|---:|---:|---:|
| Incumbent | 62.48% | Reference | — |
| Incumbent shortlist, simulated value only | 64.35% | +1.88 [-5.19, +9.19] | — |
| Original PPO outsiders | 58.67% | -3.81 [-9.42, +1.15] | 23/841 |
| Original PPO outsiders, simulated value only | 66.54% | +4.06 [-2.92, +11.13] | 121/834 |
| Updated PPO outsiders | 58.67% | -3.81 [-9.42, +1.15] | 23/841 |
| Updated PPO outsiders, simulated value only | 65.73% | +3.25 [-3.98, +10.56] | 122/824 |

Updating PPO with the normal final prior changed full-game score by +0.00 [+0.00, +0.00] points.

Updating PPO with simulated value alone changed full-game score by -0.81 [-3.25, +1.63] points.

Removing the final prior with the original shortlist changed full-game score by +1.88 [-5.19, +9.19] points.

| Single-board measure | Fitting boards, points [95%] | Held-out boards, points [95%] |
|---|---:|---:|
| Choose incumbent or one of two original tail slots on three draws, score on the other three | +2.30 [-0.32, +5.33] | +7.79 [+1.06, +16.19] |
| Choose incumbent or one of four new PPO moves on three draws, score on the other three | +3.94 [+1.23, +6.98] | +5.39 [-1.60, +13.68] |
| Updated versus initial PPO top proposal on independent terminal draws | -1.57 [-4.30, +0.39] | +1.08 [+0.00, +3.25] |

The update changed membership of the two highest-ranked outside proposals on 2.92% of held boards, weighted by opponent. For the policy comparison, two fitting draws and all six held draws were excluded from PPO fitting. The three-versus-three headroom diagnostic averages all twenty splits. The candidate pools differ in size.

The selected policy alternatepponoprior scored 65.94% on the 640-game league.

[Protocol](protocol.md) · [Exact rosters and submitted fours](team-matrix.md) · [All paired full games](selection.json) · [Terminal training boards and commands](boards.json) · [Independent-draw results](branches.json) · [League audit](verified.json)
