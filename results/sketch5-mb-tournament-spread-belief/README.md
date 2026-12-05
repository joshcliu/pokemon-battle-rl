# Can learning hidden tournament stats improve the PPO search player?

Using 274 fitting rosters, we fitted retrieval weights by roster-level cross-validation. At play time the predictor received public species, ability, item, moves and roster composition. All four frozen PPO model seeds retained the same move candidates, native preview, reserve hypotheses, world budget and three-turn search. The held calibration used 58 opposing rosters.

| Hidden-spread distribution | Held stat CRPS (lower is better) | Mean absolute Speed error | First 128 games | Second 128 games | Pooled score | Paired change vs original, points [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Original prior | 5.32 | 9.81 | 64.35% | 69.31% | 66.83% | Reference |
| Two learned and two original profiles | 4.18 | 8.14 | 68.73% | 66.06% | 67.40% | +0.56 [-4.27, +5.31] |
| Four learned profiles | 3.91 | 7.08 | 69.71% | 64.60% | 67.16% | +0.32 [-5.89, +6.42] |

With the real private spread provided only to a separately isolated diagnostic, search scored 70.44% on the first 128 games compared with 64.35% for the original. The paired difference was +6.08 [-2.10, +14.44] points. Exact spreads can still interact with inaccurate opponent move or continuation predictions, so this score is an empirical diagnostic rather than a theoretical upper bound.

The locked selection decision was no candidate advanced.

[Exact shared teams, native fours and simulator seeds](../sketch5-mb-rollout-precision/teams.md) · [All public-policy results](selection.json) · [Held hidden-stat forecasts](calibration.json) · [Separate private diagnostic](private-diagnostic.json) · [Locked protocol](protocol.md)
