# Should the search world remember previous knockouts?

The native simulator powers Last Respects from the number of fallen allies. The archived planner's reconstructed worlds started that counter at zero. Direct simulator checks verified 50, 100 and 150 base power after zero, one and two prior KOs on either side. All model checkpoints were frozen.

| Candidate | Weighted full-game score | Change vs original, points [paired 95%] | Requests with an affected active move |
|---|---:|---:|---:|
| Original PPO selector | 69.79% | — | — |
| Restore prior KOs in simulated damage | 71.33% | +1.54 [+0.00, +3.90] | 89 / 1130 |
| Correct KO-dependent move ranking | 70.52% | +0.73 [-1.71, +3.17] | 97 / 1150 |
| Both corrections | 70.60% | +0.81 [-2.35, +4.06] | 91 / 1141 |

The interaction was -1.46 points [-3.65, +0.00].

Selected for the full league: nativefallencounter.
640-game frozen score: 69.60%.


[Protocol](protocol.md) · [All fixtures and choices](selection.json) · [Exact team matrix and move incidence](team-matrix.md) · [League verification](verified.json)
