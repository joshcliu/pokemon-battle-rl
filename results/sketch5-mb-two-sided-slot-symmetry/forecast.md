# Relabeling the opposing active slots before predicting their moves

All public spread and reserve draws were held fixed. Predictions from each coordinate convention were mapped back to the same Pokémon, move targets and switch slots.

| Opponent forecast | Supported log loss | Exact joint command | Change in exact accuracy, points [95%] |
|---|---:|---:|---:|
| native | 2.6496 | 30.39% | +0.00 [+0.00, +0.00] |
| six | 2.6024 | 30.18% | -0.21 [-2.25, +1.97] |
| twentyfour | 2.5900 | 30.74% | +0.35 [-1.71, +2.53] |

The archived policy reproduced its actions across all 128 full replays. Of 996 scored decisions, 680 had two living active Pokémon on each side and allowed relabeling.

The twentyfour forecast qualified for the full-game factorial.

[Protocol](protocol.md) · [All forecast outcomes, native fours, teams and fixture seeds](forecast.json)
