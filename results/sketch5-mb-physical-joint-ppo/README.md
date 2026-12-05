# Joint PPO on the probability of each physical battle order

The route control clips changes in the probability of selecting a particular shortlist and then an order from it. The treatment first sums the probabilities of all routes that submit the same battle order. Both update the two heads together from the same four paired terminal draws per physical order on 512 fitting boards. The frozen PPO backbones and search budget are identical. The expected-return gradients agreed at initialization, and transferring mass between equivalent routes preserved the physical-order objective.

| Player | Diagnostic single-turn gain, points [95%] | First 128 | Second 128 | Pooled | Change vs ordinary search, points [95%] | Shortlist changes / requests | Final overrides / offers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original search | +0.00 [+0.00, +0.00] | 73.85% | 69.71% | 71.78% | Reference | 0 / 1669 | 0 / 0 |
| Route-level joint PPO | +0.39 [+0.00, +1.16] | 71.50% | 68.17% | 69.83% | -1.95 [-4.71, +0.77] | 104 / 1656 | 23 / 1655 |
| Physical-order joint PPO | +1.35 [+0.00, +3.10] | 68.25% | 66.54% | 67.40% | -4.39 [-7.64, -1.22] | 346 / 1630 | 30 / 1629 |

Physical versus route clipping changed the full-game score by -2.44 [-5.32, +0.41] points. Their complete transcripts differed on 85 of 256 matched games. On the reused 80 single-turn positions, their physical choices differed on 4. Full-game evaluation used a fresh set of 128 reciprocal pairs.

The registered promotion decision was **no candidate advanced**.

| Opponent | Original | Route PPO | Physical PPO |
|---|---:|---:|---:|
| champion-bc-reply | 68.75% | 65.00% | 66.25% |
| champion-heuristic | 61.25% | 61.25% | 52.50% |
| independent-ppo | 84.38% | 84.38% | 84.38% |
| released-bc | 90.62% | 84.38% | 87.50% |
| round2-reference | 78.12% | 78.12% | 75.00% |

[Registered training objective](protocol.md) · [Matched teams and submitted fours](teams.md) · [Paired scores](selection.json) · [Training divergence and invariance checks](fit.json)
