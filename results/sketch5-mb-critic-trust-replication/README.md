# Fresh games for the gated neural critic

Each player started from native team preview on the same 512 fixtures. The baseline uses its historical learned proposer and leaf evaluator. The independent linear chooser and frozen hybrid use the same independent proposer and the same rule for overriding search. The hybrid assigns the choice of replacement to the archived neural critic. The new player uses paired terminal outcomes to decide whether to accept a different neural replacement.

| Policy | W–D–L | First 256 | Second 256 | Weighted score | Change vs ordinary search, points [95%] |
|---|---:|---:|---:|---:|---:|
| Ordinary search | 343–0–169 | 63.67% | 69.34% | 66.51% | Reference |
| Linear chooser | 341–0–171 | 65.17% | 67.11% | 66.14% | -0.36 [-2.33, +1.62] |
| Frozen hybrid | 336–0–176 | 64.76% | 65.45% | 65.10% | -1.40 [-3.39, +0.57] |
| Learned trust rule | 338–0–174 | 64.76% | 66.26% | 65.51% | -0.99 [-2.98, +0.99] |

| Paired comparison | Change, points [95%] | Games improved | Games worsened |
|---|---:|---:|---:|
| Frozen hybrid vs Linear chooser | -1.04 [-2.05, -0.06] | 1 | 6 |
| Frozen hybrid vs Ordinary search | -1.40 [-3.39, +0.57] | 11 | 18 |
| Learned trust rule vs Linear chooser | -0.63 [-1.46, +0.16] | 1 | 4 |
| Learned trust rule vs Frozen hybrid | +0.41 [+0.00, +1.02] | 2 | 0 |
| Learned trust rule vs Ordinary search | -0.99 [-2.98, +0.99] | 12 | 17 |
| Linear chooser vs Ordinary search | -0.36 [-2.33, +1.62] | 13 | 15 |

| Opponent | Games per policy | Weight | Ordinary | Linear | Hybrid | Trust rule |
|---|---:|---:|---:|---:|---:|---:|
| champion-bc-reply | 160 | 32.50% | 59.38% | 60.00% | 57.50% | 58.13% |
| champion-heuristic | 160 | 32.50% | 60.00% | 59.38% | 58.13% | 58.75% |
| independent-ppo | 64 | 11.67% | 78.12% | 78.12% | 79.69% | 79.69% |
| released-bc | 64 | 11.67% | 87.50% | 82.81% | 82.81% | 82.81% |
| round2-reference | 64 | 11.67% | 71.88% | 73.44% | 73.44% | 73.44% |

## Training the decision between replacements

From 512 fresh calibration episodes on training rosters, 134 produced a first disagreement over which replacement to play. Each supplied four paired terminal draws, yielding 1,072 continuations. After forcing either move, the linear policy finished both games. With both rosters excluded from the gate fit, it accepted 16 of 134 neural alternatives. The unweighted mean observed single-move gain of always using the neural alternative was +1.49 points on those disagreements. Using the roster-excluded rule changed it to +0.56 points relative to always keeping the linear choice.

In full games the trust player encountered 3,303 eligible search decisions, changed the ordinary move on 283 and saw 137 different neural replacements. It accepted 16 of them.

All 256 unordered roster pairs differ from the preceding 256-game panel. Of these, 0 were absent from all indexed historical schedules. The 58 validation rosters and the calibration rosters are disjoint by roster contents. Each matchup has a fresh opposing-policy and model-seed assignment for that pair and a fresh battle seed. The 95% intervals resample reciprocal pairs within opponent and panel. The four checkpoint seeds are 2–5.

| Rule at one training disagreement | Terminal score gain over linear, points [95%] |
|---|---:|
| Always use the neural replacement | +1.57 [-1.41, +4.65] |
| Roster-excluded trust rule | +0.53 [-0.57, +1.90] |
| Pick using three paired draws, score on the unused fourth | +2.47 [+0.38, +4.94] |

These effects condition on a disagreement and weight calibration episodes using the league opponent mixture. The uncertainty resamples episodes within opponent and seed, holding the cross-fitted predictions fixed. The third rule uses additional terminal information during selection. Each score measures one move followed by the linear continuation.

[Locked protocol](protocol.md) · [Teams, submitted fours and battle seeds](teams.md) · [All scores and transcripts](evaluation.json) · [Training disagreements and paired labels](calibration.json) · [Fitted trust rule](trust.json) · [Earlier neural critic](../sketch5-mb-neural-move-critic/README.md)
