# A shared game-return loss for forecasting replies and choosing both allied commands

Both arms trained on 155 positions and were checked on 64 positions from held-out rosters. The allied critic received identical natural and forced terminal outcomes. In the joint arm, the natural terminal error also updated the public opponent forecast. Each candidate still made one joint allied decision at a time.

| Policy | Weighted score in 128 full games | Change vs incumbent, points [paired 95%] | Held-out reply Brier score |
|---|---:|---:|---:|
| Frozen incumbent | 61.19% | Reference | — |
| Detached terminal gradient | 54.21% | -6.98 [-16.00, +1.96] | 0.579 |
| Joint terminal gradient | 56.56% | -4.62 [-13.48, +4.15] | 0.578 |

Passing the terminal gradient into the forecaster changed full-game score by +2.35 points [+0.00, +5.44] compared with detaching that gradient. The three-class Brier score measures the quality of the predicted probabilities. Lower is better.

On held-out positions the average total-variation distance between the two forecasts was 0.55%. Their selected allied moves differed on 6.25% of positions after equal weighting by opponent and matchup.

Neither arm reached the one-point improvement required for league promotion.

[Protocol](protocol.md) · [All training positions, team assignments and fours](../sketch5-mb-joint-payoff/matrix.json) · [Held-out branch estimates and forecast quality](branches.json) · [Full-game scores and exact team matrix](selection.json) · [Frozen league team matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)
