# Can a native first turn reduce noise in joint training?

The estimator predicts how much the same simulated turn's HP change, knockouts and immediate finish explain fluctuations in final win score. It uses the expected one-turn signal from independent cheap draws to correct a two-ending estimate. Training and evaluation each used 64 separate positions on training rosters. The outcome being estimated is still terminal match score.

| Estimate | Paired squared error against independent endings | Gain from its selected move on other endings, points |
|---|---:|---:|
| Two terminal draws | 0.14594 | +2.40 |
| Same two endings and native one-turn correction | 0.14423 | +1.73 |

The paired error difference was -0.0017 [-0.0061, +0.0025]. The change in the independently scored move gain was -0.6632 [-2.6910, +1.2049] points. The correction used 4,432 extra one-transition samples. Median value and full-game policy performance are separate questions.

All 20 matched terminal replay checks passed. 64 of 64 evaluation positions had multiple physical moves. The prespecified screen for fitting a downstream policy **did not pass**. The paired bootstrap resamples whole boards within opponent. Neither the shifted panel nor any reserve game enters this diagnostic.

[Protocol](protocol.md) · [Each board and both lineups](diagnostic.json) · [Fitted coefficients](coefficients.json)
