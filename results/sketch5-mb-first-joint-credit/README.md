# Training the shortlist proposer and final chooser together

All four learned players use both heads in battle. Only the targets and per-menu training weights change. Each uses the same 374 fitting games with a first disagreement, the same native continuations, and the same fixed PPO backbones. In every evaluation fixture all players receive identical six-Pokémon rosters, native BC lineups, opposing policy and simulator seeds.

| How the two heads trained | First 128 | Second 128 | Full-game score | Change vs independent, points [95%] | Held first-decision gain, points [95%] |
|---|---:|---:|---:|---:|---:|
| Ordinary search | 68.42% | 64.92% | 66.67% | — | +0.00 [+0.00, +0.00] |
| Independent targets | 67.60% | 64.10% | 65.85% | Reference | -0.93 [-2.36, +0.45] |
| Downstream credit only | 69.15% | 64.92% | 67.03% | +1.18 [+0.00, +2.72] | -0.57 [-1.99, +0.76] |
| Reach weighting only | 67.60% | 64.10% | 65.85% | +0.00 [+0.00, +0.00] | -0.93 [-2.36, +0.45] |
| Credit in both directions | 69.15% | 64.92% | 67.03% | +1.18 [+0.00, +2.72] | -0.57 [-1.99, +0.76] |

The full-game difference-in-differences interaction was -0.00 [-0.00, -0.00] percentage points. Two-way training changed the score by +0.36 [-1.58, +2.31] points versus ordinary search and +0.00 [+0.00, +0.00] versus passing downstream credit alone.

Cross-fitted provisional proposers favored the alternate menu at 6 of 61 informative chooser boards. The chooser supplied a different terminal target on 3 of 332 proposer boards with equal menu weighting and on 4 with reach weighting. The registered decision was **no candidate advanced**.

[Training protocol](protocol.md) · [All team assignments, seats and native fours](../sketch5-mb-first-disagreement/teams.md) · [Paired full-game outcomes](selection.json) · [Held first-decision outcomes](held.json)
