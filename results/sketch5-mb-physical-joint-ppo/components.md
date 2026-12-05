# Which part of physical-order PPO changed the outcome?

This analysis followed the primary scores. The trained proposer and chooser are identical to the physical-order PPO challenger. All four deployed combinations have the same search and preview budget. The final row is an offline intervention that changes the first differing move and gives control back to ordinary search.

| Policy | First 128 | Second 128 | Weighted full-game score | Change vs ordinary search, points [95%] |
|---|---:|---:|---:|---:|
| Ordinary search | 73.85% | 69.71% | 71.78% | Reference |
| Learned proposer only | 69.88% | 67.27% | 68.57% | -3.21 [-6.33, -0.32] |
| Learned final chooser only | 72.23% | 68.98% | 70.60% | -1.18 [-3.17, +0.77] |
| Both learned heads | 68.25% | 66.54% | 67.40% | -4.39 [-7.64, -1.22] |
| First differing order only | 67.44% | 67.27% | 67.35% | -4.43 [-7.96, -0.98] |

The proposer–chooser interaction was +0.00 [-1.22, +1.22] points. Relative to using both heads throughout, using their first changed order and then reverting to ordinary search changed the score by -0.04 [-1.22, +1.09] points. Both complete original transcripts were independently reproduced on all 91 fixtures where the full-game input log differed.

| Opponent | Ordinary | Proposer only | Chooser only | Both | First change only |
|---|---:|---:|---:|---:|---:|
| champion-bc-reply | 68.75% | 67.50% | 66.25% | 66.25% | 65.00% |
| champion-heuristic | 61.25% | 53.75% | 61.25% | 52.50% | 52.50% |
| independent-ppo | 84.38% | 84.38% | 84.38% | 84.38% | 84.38% |
| released-bc | 90.62% | 90.62% | 87.50% | 87.50% | 90.62% |
| round2-reference | 78.12% | 75.00% | 78.12% | 75.00% | 75.00% |

[Post-result diagnostic protocol](component-protocol.md) · [All paired results](components.json) · [Exact teams and native fours](teams.md) · [Registered primary comparison](README.md)
