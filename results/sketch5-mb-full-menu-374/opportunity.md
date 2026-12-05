# Could a better choice at these positions improve the terminal outcome?

Each of 374 distinct training-roster games supplied its first disagreement and three matched native outcomes for each distinct physical order. The rollout selector chose using two draws per action and was scored on the unused draw, averaging all three splits. The two fitted policies used only public features on positions whose two rosters had been excluded from fitting.

| Rule on the single recorded decision | Terminal score change vs ordinary move, points [95%] |
|---|---:|
| Rollout selection among the narrow override routes | +2.87 [+0.75, +5.13] |
| Rollout selection among the incumbent menu's orders | +5.31 [+2.57, +8.19] |
| Rollout selection among both menus' orders | +5.87 [+3.06, +8.80] |
| Independent heads with both rosters excluded | -1.72 [-3.45, -0.01] |
| Joint heads with both rosters excluded | -0.73 [-2.17, +0.67] |

Opening both complete menus for rollout selection changed the held-draw gain by +3.00 [+0.50, +5.68] points relative to the narrow choices, and by +0.57 [-0.17, +1.45] over the complete incumbent menu. These measurements use the incumbent for all further turns after the single intervention. The rollout selector receives training-only outcome information. It measures the advantage available at these disagreements and does not measure a deployed player's win rate.

[From-preview evaluation](README.md) · [Positions and measured effects](opportunity.json)
