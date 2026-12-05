# Train the allied move policy with the opponent forecast used in play

The opponent network predicts both opposing orders. The allied policy scores legal combinations of our two commands. We froze the six-order opponent model, then fitted the allied head to terminal wins with either the original or the deployed forecast as input. All heads use the same 4,096 terminal outcomes. Every full game used the six-order forecast.

| Allied decision policy | Weighted score in 128 full games | Change vs forecast alone, points [95%] | Branch gain on 64 boards |
|---|---:|---:|---:|
| Six-order forecast alone | 61.58% | Reference | Reference |
| Partner head trained with alphabetical forecasts | 60.85% | -0.73 [-6.42, +4.96] | +0.78 pp |
| Additive head trained with six-order forecasts | 59.40% | -2.19 [-7.62, +3.33] | -0.62 pp |
| Partner head trained with six-order forecasts | 61.02% | -0.56 [-6.42, +5.13] | +0.16 pp |

Training with the deployed forecasts changed weighted full-game score by +0.17 points [-5.44, +5.69].

Adding the partner interaction under the deployed forecast changed weighted full-game score by +1.62 points [-4.38, +7.79].

The updated forecaster’s top command was among the four measured options on 63/64 held-out boards. Branch gains compare within the measured four. Full games use the ordinary eight-option shortlist.

No challenger cleared the one-point gain needed for a league evaluation.

[Protocol](protocol.md) · [Board parity and shortlist coverage](features.json) · [Full-game teams, lineups and results](selection.json) · [Six Pokémon on each roster](../sketch5-mb-wide-partner-credit/team-matrix.md) · [League verification](verified.json)
