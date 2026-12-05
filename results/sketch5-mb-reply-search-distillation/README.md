# Teaching the opponent model a champion’s joint move rankings

The public student learned from 3,587 supported observed joint commands. The second student also received the champion’s scores for alternative pairs on 1,143 fitting decisions. Both updated only the final output layer of the incumbent reply model.

| Opponent predictor | Exact pair on held-out decisions | Supported log loss | Held-out teacher cross-entropy | Full-game validation |
|---|---:|---:|---:|---:|
| Frozen incumbent | 35.67% | 2.228 | 2.191 | 61.19% |
| Observed choice only | 35.67% | 2.225 | 2.188 | 62.00% |
| Observed choice and searched alternatives | 35.89% | 2.240 | 2.147 | 61.92% |

Adding search supervision changed the 128-game score by -0.08 points [paired 95% interval -4.06, +3.90]. Move accuracy uses 996 roster-disjoint decisions and the teacher metric uses 289 decisions with a supported shortlist.

Neither student gained the required one point over the incumbent for the 640-game league.

[Protocol](protocol.md) · [Exact fitting fixtures](inputs.json) · [Held-out prediction metrics](metrics.json) · [Exact full-game validation teams, fours and outcomes](selection.json) · [League teams](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)
