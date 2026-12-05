# Learning opponent replies for joint doubles search

Each policy plays a full game from native team preview. The same contextual transformer proposes eight joint commands, tests eight public worlds for three turns, and uses the same leaf value. The first challenger fits the opposing move pair seen in those positions. The second learns from terminal game outcomes when to use that forecast.

| Policy | Weighted score | Difference from original replies, points [paired 95%] |
|---|---:|---:|
| Contextual scorer with original opponent replies | 59.95% | Reference |
| Learned opponent replies | 60.75% | +0.79 [-3.45, +5.25] |
| Learned replies with terminal-return gate | 58.54% | -1.42 [-5.41, +2.46] |

The gate changed the score by -2.21 [-6.69, +2.34] points relative to using learned replies on every searchable decision. The interval resamples the 16 reciprocal team matchups and is conditional on training seeds 2–5. Each arm played the same 640 games against five opponents.

| Opponent | Weight | Original replies | Learned replies | With gate |
|---|---:|---:|---:|---:|
| champion-bc-reply | 32.50% | 53.91% | 54.69% | 50.78% |
| champion-heuristic | 32.50% | 45.31% | 49.22% | 46.88% |
| independent-ppo | 11.67% | 76.56% | 78.12% | 74.22% |
| released-bc | 11.67% | 89.84% | 85.94% | 84.38% |
| round2-reference | 11.67% | 71.09% | 67.19% | 71.09% |

## Did the model learn opposing move pairs?

The 640 collection games yielded 4,676 observed simultaneous responses. The split used 256 distinct fitting matchups and 64 matchups using a disjoint roster pool, with two games per matchup. On the 996 held-out decisions, 982 observed pairs were available in at least one of the eight modeled worlds.

| Held-out predictor | Weighted exact-pair accuracy, all positions | Joint log loss, supported positions |
|---|---:|---:|
| Original BC | 27.96% | 2.802 |
| Fitted reply model | 35.67% | 2.228 |

## When did changing the joint move help?

The two policies generated 320 fresh full-game trajectories. On 224 trajectories we found a disagreement and measured each alternative under six matched terminal draws. This used 2,316 distinct terminal continuations. The validation set covered 32 held-out matchups before requiring a disagreement. The mean change on selected validation disagreements was +9.46 win points for always taking the new move and +5.22 for the gate. These estimates condition on reaching a disagreement and continuing with the original contextual search.

On 6 unique held-out boards from 6 matchups, both Pokémon changed moves and both crossed combinations were legal. Selecting among all four moves on three matched draws and scoring on the other three gave the joint ranking +1.73 win points relative to fitting separate move values [+0.74, +2.72]. Each team matchup contributes once within opponent.

Neither arm reached the 70% development threshold for the 1,280-game confirmation.

[Exact teams, four-Pokémon lineups, opponents and seeds](team-matrices.json) · [Verified scores and branch estimates](verified.json) · [Locked protocol](protocol.md)
