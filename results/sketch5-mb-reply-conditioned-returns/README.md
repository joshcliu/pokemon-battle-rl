# Does learning both parts help on full battles?

We played 1,280 counterfactual continuations from 128 fitting and 32 held-out positions. Each position came from a separate matchup where knowing the opposing order had changed the planner’s preferred move. Fitting used the terminal score under a fresh opposing reply, with the original six-order policy playing subsequent turns.

| Opponent forecast and allied chooser | Weighted full-game score | Change vs frozen, points [paired 95%] |
|---|---:|---:|
| Frozen policy | 64.47% | Reference |
| Updated opponent forecast alone | 63.74% | -0.73 [-3.98, +2.48] |
| Updated allied chooser alone | 59.03% | -5.44 [-11.41, +0.57] |
| Both updates | 60.98% | -3.49 [-9.33, +2.40] |

The allied update changed 575 choices with the frozen forecast and 542 with the updated forecast. Each arm played the same 256 full games. The combined player’s change against updating only the forecast was -2.76 [-8.93, +3.32] points. Against updating only the allied chooser, it was +1.95 [-1.18, +5.11] points.

The factorial interaction was +2.68 [-2.07, +7.23] points. This measures whether combining the two updates adds more than the sum of their separate effects.

| Informed allied move minus original move | Fitting boards, points [95%] | Held-out boards, points [95%] |
|---|---:|---:|
| Estimated by the informed search | +8.53 [+7.03, +10.15] | +5.36 [+3.41, +7.61] |
| Terminal score with original opposing move committed | +11.33 [+5.00, +17.96] | +2.58 [-6.83, +11.83] |
| Terminal score with a fresh natural opposing move | +10.94 [+4.28, +17.61] | -0.33 [-9.75, +8.92] |
| Extra benefit of committing the original opposing move | +0.39 [-2.33, +3.11] | +2.92 [-1.46, +8.75] |
| Terminal score of the public chooser versus original, measured pair only | +4.66 [+1.16, +8.19] | +0.00 [-4.88, +4.88] |

On held-out boards, a fresh opponent draw repeated the originally recorded order 81.0% of the time. The branch estimates apply to the subset of turns where the two planners originally disagreed. The full-game factorial starts at native preview. Its intervals resample reciprocal roster pairs within opponent.

Training-only cross-validation chose allied update strengths 0.5, 1.0, 0.5, 0.5 for seeds 2 through 5.

The combined player did not clear the one-point promotion margin over all three controls.

## How the updates transferred across opponents

| Opponent | Frozen | Updated forecast | Updated chooser | Both |
|---|---:|---:|---:|---:|
| released-bc | 96.88% | 96.88% | 90.62% | 93.75% |
| independent-ppo | 87.50% | 87.50% | 81.25% | 78.12% |
| round2-reference | 68.75% | 62.50% | 62.50% | 68.75% |
| champion-heuristic | 56.25% | 57.50% | 47.50% | 47.50% |
| champion-bc-reply | 51.25% | 50.00% | 50.00% | 53.75% |

## Held-out battle examples

- MB173 against MB445, released-bc, seed 3, turn 4. Knowing the order `move dragonclaw 2, move closecombat 1` changed our move from `switch Staraptor, move dragonclaw 1` to `move spikyshield, switch Staraptor`. With that order committed, their mean terminal scores were 0% and 100%. With freshly drawn opposing moves, they were 100% and 100%.
- MB362 against MB244, released-bc, seed 3, turn 2. Knowing the order `move shadowball 1, move direclaw 2` changed our move from `move waterspout, move flareblitz 2` to `move waterspout, switch Maushold`. With that order committed, their mean terminal scores were 50% and 100%. With freshly drawn opposing moves, they were 50% and 100%.

Examples use the first qualifying held-out fixture in index order for each observed pattern. Each score averages two matched draws.

[Protocol](protocol.md) · [Exact rosters, leads, reserves and seeds](../sketch5-mb-decision-weighted-replies/team-matrix.md) · [All full-game outcomes](selection.json) · [Training boards and lineups](boards.json) · [Paired terminal branches](returns.json) · [Frozen league verification](verified.json)
