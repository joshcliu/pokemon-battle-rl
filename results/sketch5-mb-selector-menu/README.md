# Which candidate moves give a joint selector useful choices?

We restored 80 held training-roster positions. All four incumbent seeds used their fitted proposer and eight searched legal move pairs. Six new matched continuations per distinct move cost 1,374 native game endings. Expanding the selector menu added a distinct move on 79 boards.

| Choice using three endings | Gain over keeping search on three independent endings, points [95%] |
|---|---:|
| Original alternative | +0.29 [-0.11, +0.98] |
| PPO actor’s favorite | +4.01 [+0.81, +8.79] |
| Original alternative, actor favorite and forecast runner-up | +5.98 [+1.97, +11.18] |
| Always take the PPO favorite | -5.01 [-13.08, +3.17] |

The actor-only menu changed estimated opportunity by +3.72 [+0.40, +8.54] points relative to the original. The expanded menu changed it by **+5.69 [+1.72, +10.87]**. A chooser conditioned on future endings is a diagnostic for repeatable differences between moves. A playable chooser has to infer those differences from the public board.

| Opponent | Expanded minus original, points |
|---|---:|
| champion-bc-reply | +1.15 |
| champion-heuristic | +11.77 |
| independent-ppo | +2.92 |
| released-bc | +3.12 |
| round2-reference | +6.77 |

The predeclared criterion for collecting new training targets was **met**.

[Locked protocol](protocol.md) · [All 80 team pairings, native fours, commands and paired outcomes](decision.json)
