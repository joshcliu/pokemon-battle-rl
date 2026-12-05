# Does passing terminal credit both ways improve joint training?

The first chooser saw 384 training positions. On a disjoint bank of 128 three-shortlist positions it changed the selected move on 62 of 384 menus. On 17 menus this changed the proposer's measured return target. Independent and coupled proposers selected different shortlists on 16 of the 128 fitting boards. Out-of-fold coupled proposer visits across the three shortlists were [88, 10, 30].

| Training | Single-turn gain vs search, points [95%] | First 128 | Second 128 | Pooled | Full-game change vs search, points [95%] | Changed shortlists / opportunities | Final overrides / opportunities |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original search | +0.00 [+0.00, +0.00] | 62.65% | 68.25% | 65.45% | Reference | 0 / 1646 | 0 / 0 |
| Independent heads | +0.97 [-0.39, +2.71] | 62.81% | 65.25% | 64.03% | -1.42 [-6.36, +3.66] | 472 / 1662 | 250 / 1658 |
| Credit to proposer | +1.16 [-0.19, +2.90] | 64.44% | 64.27% | 64.35% | -1.09 [-5.68, +3.49] | 507 / 1655 | 245 / 1652 |
| Feedback to chooser | +0.97 [-0.39, +2.71] | 65.17% | 64.44% | 64.80% | -0.65 [-5.72, +4.51] | 464 / 1661 | 267 / 1657 |
| Both directions | +1.16 [-0.19, +2.90] | 65.98% | 64.27% | 65.12% | -0.32 [-5.27, +4.67] | 497 / 1642 | 257 / 1639 |

Both directions versus independently trained heads changed full-game score by +1.09 [-2.48, +4.63] points. The factorial interaction was +0.00 [-1.62, +1.62] points. Intervals use a paired team-pair bootstrap within opponent and half. The full-game panel was shared prospectively with the fixed-proposer critic study.

The single-turn test used 80 eligible positions in 80 separate games, with six matched terminal draws per distinct physical order. It reused 1308 previously measured endings. It ran 452 additional endings, including 20 matched replay checks. The two fully trained players submitted different physical orders on 8 positions. No-eligible-turn games contribute zero.

The registered promotion decision was **no candidate advanced**.

| Opponent | Original | Independent | Credit to proposer | Feedback to chooser | Both |
|---|---:|---:|---:|---:|---:|
| champion-bc-reply | 56.25% | 60.00% | 55.00% | 58.75% | 55.00% |
| champion-heuristic | 58.75% | 56.25% | 60.00% | 58.75% | 61.25% |
| independent-ppo | 84.38% | 78.12% | 78.12% | 78.12% | 78.12% |
| released-bc | 84.38% | 78.12% | 84.38% | 78.12% | 84.38% |
| round2-reference | 71.88% | 68.75% | 68.75% | 71.88% | 71.88% |

[Registered design](protocol.md) · [All team assignments and submitted fours](teams.md) · [Paired full-game results](selection.json) · [Single-turn choices](held.json)
