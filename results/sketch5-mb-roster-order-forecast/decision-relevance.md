# Did forecasts improve on turns where knowing the opposing order changed our move?

Two archived games shared each original trajectory until a diagnostic planner first chose a different allied pair after seeing the opposing player's committed order. At those common positions, compare the two legal public forecasts with the deployed learned reply correction. This uses the historical contextual planner to identify sensitive turns. The deployed forecasts receive only the player's normal information.

| Matched positions | Decisions / fixtures | Alphabetical accuracy | Six-order accuracy | Change, points [paired 95%] | Supported negative log likelihood, old → new |
|---|---:|---:|---:|---:|---:|
| Revealing the reply changed the allied pair | 109 / 63 | 22.94% | 23.85% | +0.92 [-4.50, +6.42] | 2.988 → 2.888 |
| Earlier or never changed | 255 / 55 | 27.84% | 29.02% | +1.18 [-2.05, +4.04] | 2.629 → 2.544 |

Later turns on diverged trajectories are excluded. These descriptive subgroup rates pool decisions within each group and resample roster fixtures. Identification as a sensitive turn depends on the historical planner and the single realized enemy command.

[Per-decision results](decision-relevance.json) · [Paired forecasts](adjusted-forecast.md) · [Original informed-planner experiment](../sketch5-mb-reply-information/README.md)
