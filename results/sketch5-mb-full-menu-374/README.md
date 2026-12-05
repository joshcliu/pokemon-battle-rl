# Eight-move search with 374 matched training positions

All learned eight-move heads in the primary comparison saw the same 374 first disagreements from 1,024 training-roster games. The three paired terminal draws per distinct physical action provided 10,761 action outcomes. We reused 3,729 action outcomes and collected 7,032 new ones, plus 930 matching replays. No evaluation roster entered fitting.

| Policy | W–D–L | First 128 | Second 128 | Weighted score | Change vs ordinary search, points [95%] |
|---|---:|---:|---:|---:|---:|
| Ordinary search | 172–0–84 | 68.42% | 64.92% | 66.67% | Reference |
| Independent eight-move heads, 374 boards | 178–0–78 | 72.23% | 65.48% | 68.85% | +2.19 [-0.66, +5.23] |
| Joint eight-move heads, 374 boards | 177–0–79 | 71.42% | 65.48% | 68.45% | +1.78 [-1.30, +4.91] |

| Paired comparison | Weighted difference, points [95%] | Games improved | Games worsened |
|---|---:|---:|---:|
| Joint eight-move heads, 374 boards vs Independent eight-move heads, 374 boards | -0.41 [-1.22, +0.00] | 0 | 1 |
| Joint eight-move heads, 374 boards vs Ordinary search | +1.78 [-1.30, +4.91] | 12 | 7 |
| Independent eight-move heads, 374 boards vs Ordinary search | +2.19 [-0.66, +5.23] | 12 | 6 |
| Joint eight-move heads, 374 boards vs Joint eight-move heads, 64 boards | +5.56 [+0.04, +11.08] | 33 | 19 |
| Independent eight-move heads, 374 boards vs Independent eight-move heads, 64 boards | +5.28 [-0.16, +10.72] | 31 | 18 |
| Joint eight-move heads, 374 boards vs Narrow chooser with downstream credit, 374 boards | +1.42 [-1.71, +4.58] | 12 | 8 |
| Joint eight-move heads, 374 boards vs Search with learned opponent stat profiles | +1.46 [-2.52, +5.40] | 15 | 11 |

## What changed in training and play

The public chooser was numerically identical in the two 374-board policies. It had 374 fitting boards and the proposer had 332. Using the cross-fitted chooser's selected actions changed 17 proposer return targets. On positions evaluated with both rosters excluded from fitting, single-decision gain versus the original move was -1.72 [-3.45, -0.02] points for independent heads and -0.73 [-2.16, +0.69] for joint training.

| Policy | Times alternate menu used | Changed final moves / eligible search decisions |
|---|---:|---:|
| Independent eight-move heads, 374 boards | 43 | 127 / 1619 |
| Joint eight-move heads, 374 boards | 43 | 127 / 1617 |

## Previously trained search controls

Ordinary search includes the incumbent's trained proposer and leaf evaluation. The earlier planner control removes the learned shortlist correction and retains the shared pretrained components. The second control uses learned tournament stat profiles when forecasting opposing replies. Its baseline mode reproduced every action transcript on 20 fixtures.

| Policy | W–D–L | Weighted score | Change vs ordinary search, points [95%] |
|---|---:|---:|---:|
| Search before learned shortlist correction | 172–0–84 | 66.67% | +0.00 [-4.79, +4.75] |
| Search with learned opponent stat profiles | 173–0–83 | 66.99% | +0.32 [-1.67, +2.31] |
| Independent eight-move heads, 64 boards | 165–0–91 | 63.57% | -3.09 [-8.66, +2.47] |
| Joint eight-move heads, 64 boards | 163–0–93 | 62.89% | -3.78 [-9.43, +1.82] |
| Narrow chooser with downstream credit, 374 boards | 173–0–83 | 67.03% | +0.36 [-1.58, +2.31] |

## Performance by opponent

| Opponent | Games per policy | Weight | Ordinary | Independent | Joint |
|---|---:|---:|---:|---:|---:|
| champion-bc-reply | 80 | 32.50% | 58.75% | 58.75% | 57.50% |
| champion-heuristic | 80 | 32.50% | 60.00% | 60.00% | 60.00% |
| independent-ppo | 32 | 11.67% | 84.38% | 87.50% | 87.50% |
| released-bc | 32 | 11.67% | 87.50% | 93.75% | 93.75% |
| round2-reference | 32 | 11.67% | 68.75% | 78.12% | 78.12% |

Each of 128 reciprocal team pairs contributed two games from native team preview on checkpoint seeds 2–5. The 95% intervals resample matched reciprocal pairs within opponent and panel. These same development matchups have been examined in previous studies.

[Protocol](protocol.md) · [Exact 374 positions, roster pairs and evaluation schedule](inputs.json) · [Submitted fours and six-Pokémon roster names](../sketch5-mb-first-disagreement/teams.md) · [Every paired outcome](selection.json) · [Independent recount](recount.json)
