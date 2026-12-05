# Which observed opponent orders should receive more training weight?

Revealing the opposing order changed the six-order planner’s chosen allied pair on 752 of 3,680 fitting decisions and 188 of 996 roster-disjoint validation decisions. Both variants of the marked positions used fourfold loss weight. The uniform controls reproduced every fitted parameter from the previous experiment.

| Opponent predictor | Exact reply, all validation turns | Exact reply, sensitive turns | Sensitive-turn negative log likelihood ↓ | Weighted score on 256 full games |
|---|---:|---:|---:|---:|
| Frozen six-order forecast | 37.93% | 7.61% | 3.045 | 64.47% |
| Uniform refit | 38.37% | 8.00% | 3.071 | 62.89% |
| Shuffled fourfold weights | 37.67% | 7.73% | 3.094 | 63.29% |
| Decision-changing turns weighted fourfold | 37.69% | 8.58% | 3.080 | 63.74% |

Targeted weighting versus the uniform refit changed full-game score by +0.85 points [-1.78, +3.53]. The targeted player improved 7 outcomes and worsened 5.

Targeted weighting versus the shuffled weights changed full-game score by +0.45 points [-3.00, +3.94]. The targeted player improved 11 outcomes and worsened 10.

Targeted weighting versus the 63.94% league reference changed full-game score by -0.73 points [-4.02, +2.48]. The targeted player improved 8 outcomes and worsened 10.

The targeted model did not clear the one-point promotion margin over both controls.

Full-game intervals resample reciprocal roster pairs within opponent. Forecasting metrics average the four checkpoints on the same held positions. All policies share the battle actor, preview and simulation budget. The opponent’s submitted order was used only for offline labels.

[Protocol](protocol.md) · [Exact full-game teams and fours](team-matrix.md) · [Training and forecast-validation lineups](labels.json) · [Paired game scores](selection.json) · [League verification](verified.json)
