# Can a playable joint selector use the expanded move choices?

The fitting set contained 128 distinct boards from training-roster games and 2,240 matched native endings. Each distinct move received four draws, followed by the deployed original greedy proposer and search. Both treatments were fitted on the same public features and payoff tables. The two-head treatment optimized the return under both learned choices. The separate control held the other decision at its initial distribution for each update.

| Policy | First 128 games | Second 128 games | Pooled score | Change vs original, points [95%] | Overrides / available turns |
|---|---:|---:|---:|---:|---:|
| Original proposer and search | 72.71% | 72.23% | 72.47% | Reference | 0 / 0 |
| Separately trained heads | 77.67% | 72.23% | 74.95% | +2.48 [-0.69, +5.81] | 12 / 1650 |
| Joint proposer alone | 74.58% | 72.31% | 73.45% | +0.98 [-2.27, +4.23] | 0 / 0 |
| Joint chooser on original shortlist | 73.52% | 71.42% | 72.47% | +0.00 [-1.62, +1.62] | 16 / 1625 |
| Both jointly trained heads | 75.31% | 70.69% | 73.00% | +0.53 [-3.04, +4.10] | 16 / 1646 |

Joint versus separate training changed full-game score by **-1.95 [-4.67, +0.49] points**. Adding the chooser to the joint proposer changed it by -0.45 [-2.07, +1.14]. The deployment interaction between the two heads was -0.45 [-1.71, +0.73] points.

The selection decision was **expandedseparateheads**. These are 256 complete games on 128 reciprocal team pairings with new opponent/seed assignments. The two public decision heads are shared across the four PPO backbones. All five players use native BC preview and eight candidates, eight worlds and three turns.

| Opponent | Original | Separate heads | Joint proposer | Joint chooser | Both joint |
|---|---:|---:|---:|---:|---:|
| champion-bc-reply | 62.50% | 72.50% | 71.25% | 63.75% | 71.25% |
| champion-heuristic | 66.25% | 65.00% | 65.00% | 65.00% | 62.50% |
| independent-ppo | 90.62% | 87.50% | 84.38% | 90.62% | 84.38% |
| released-bc | 90.62% | 87.50% | 84.38% | 90.62% | 87.50% |
| round2-reference | 81.25% | 84.38% | 81.25% | 81.25% | 81.25% |

The screen score was 68.33% on 640 games. [Exact frozen fixtures](screen-team-matrix.md)

[Protocol](protocol.md) · [All training and evaluation rosters and native fours](teams.md) · [Paired comparisons](selection.json) · [Pilot on distinct training matchups](../sketch5-mb-selector-menu/README.md)
