# Using transformer battle-state features to estimate when to override search

From 384 new fitting games, 384 produced a position with a distinct alternative. Four draws per distinct physical move supplied 4,316 new native battle endings. The original 128 positions supplied 2,240 endings. Each large critic saw both sources. All four challengers use the same PPO proposer and original eight-candidate, eight-world, three-turn search. The critic receives the public board at the current decision.

| Critic | Fitting boards with contrasts | Feature width | Held error | Overrides / 80 held games | Held single-move gain, points [95%] | Full-game score | Change vs incumbent, points [95%] | Overrides / opportunities in full games |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original search | — | — | 0.0565 | 0 | Reference | 65.45% | Reference | — |
| Public, archived boards | 128 | 41 | 0.0554 | 1 | +0.00 [+0.00, +0.00] | 65.49% | +0.04 [-1.05, +1.22] | 24 / 1641 |
| Transformer, archived boards | 128 | 233 | 0.0551 | 6 | +0.39 [+0.00, +1.16] | 64.35% | -1.09 [-4.67, +2.48] | 190 / 1712 |
| Public, expanded data | 512 | 41 | 0.0542 | 2 | +0.39 [+0.00, +1.16] | 63.09% | -2.35 [-4.39, -0.36] | 69 / 1660 |
| Transformer, expanded data | 512 | 233 | 0.0554 | 4 | +0.77 [+0.00, +1.93] | 65.85% | +0.41 [-2.68, +3.25] | 154 / 1662 |

The single-turn assessment used 1,308 independent game endings on 80 eligible positions from 80 validation games. Keeping search is scored as zero gain. Amending a move after observing three draws and scoring the choice on three different draws gave +2.20 [-0.30, +5.15] points. This measures single-turn opportunity and uses information unavailable during play.

At the original data size, adding the transformer representation changed weighted full-game score by -1.14 [-4.67, +2.35] points. With the expanded fitting data the change was +2.76 [-0.73, +6.05]. The representation-by-data interaction was +3.90 [+0.00, +7.83] points.

The locked decision was **no candidate advanced**. All full-game estimates use 256 matches from native BC preview on 128 pairs with both teams swapped. Paired intervals resample the team pair within opponent and half. The four frozen backbones share each fitted critic. The large treatment jointly changes the number of boards and the source of the new positions.

| Opponent | Original | Public small | Transformer small | Public large | Transformer large |
|---|---:|---:|---:|---:|---:|
| champion-bc-reply | 56.25% | 56.25% | 55.00% | 53.75% | 56.25% |
| champion-heuristic | 58.75% | 60.00% | 60.00% | 56.25% | 60.00% |
| independent-ppo | 84.38% | 81.25% | 71.88% | 84.38% | 84.38% |
| released-bc | 84.38% | 84.38% | 84.38% | 78.12% | 84.38% |
| round2-reference | 71.88% | 71.88% | 75.00% | 71.88% | 71.88% |

The collector initially closed a shared simulator. Giving each roll-in its own process reproduced 20 earlier samples, including the observed board, submitted fours and terminal reward. A separate identity control reproduced 20 complete game transcripts while computing the contextual move features.

[Protocol](protocol.md) · [All fitting and evaluation rosters and submitted fours](teams.md) · [Held single-turn comparisons](held.json) · [Paired full-game results](selection.json)
