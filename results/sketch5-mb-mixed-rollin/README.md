# Training on positions the challenger reaches

Using challenger trajectories for half the training games changed full-game league score by +0.24 [-3.32, +4.02] percentage points relative to training on incumbent trajectories. Every candidate played the same 640 native-preview games on Sketch5.

| Policy | Weighted win rate | Change from incumbent, points [paired 95%] | Changed decisions / eligible |
|---|---:|---:|---:|
| Frozen modal-reply incumbent | 63.29% | Reference | — |
| Incumbent positions | 61.48% | -1.80 [-4.15, +0.63] | 445/2472 |
| Half incumbent, half challenger positions | 61.73% | -1.56 [-4.28, +1.85] | 477/2490 |

Of 96 proposed fitting matchups, 96 supplied complete four-action decisions on both routes and both simulator seeds. Each arm used 192 training decisions and 3,072 terminal labels. Exactly 96 mixed-arm decisions came from the challenger. Its selected prefix or move set differed on 30 of them and the public observation differed on 29. Counting shared labels once, this required 3,552 new terminal games.

Both critics predicted each alternative’s terminal win advantage over the original move using the same public search statistics and frozen transformer command representations. Each policy selected a new joint move only when all four fitting-fixture bootstrap critics predicted a gain. The challenger only generated the positions before the measured decision. The incumbent played later turns in every measured branch.

| Opponent | Weight | Incumbent wins | Incumbent-trained wins | Mixed-trained wins |
|---|---:|---:|---:|---:|
| released-bc | 11.67% | 111/128 | 103/128 | 110/128 |
| independent-ppo | 11.67% | 101/128 | 93/128 | 94/128 |
| round2-reference | 11.67% | 84/128 | 83/128 | 86/128 |
| champion-heuristic | 32.50% | 73/128 | 69/128 | 71/128 |
| champion-bc-reply | 32.50% | 70/128 | 73/128 | 68/128 |

Both sides used native BC preview. All 16 pairs below played in both directions against all five opponents with checkpoint seeds 2–5.

| Matchup | Matchup | Matchup | Matchup |
|---|---|---|---|
| MB449 ↔ MB125 | MB124 ↔ MB220 | MB228 ↔ MB52 | MB194 ↔ MB514 |
| MB541 ↔ MB423 | MB183 ↔ MB316 | MB432 ↔ MB504 | MB385 ↔ MB15 |
| MB23 ↔ MB299 | MB2 ↔ MB550 | MB264 ↔ MB249 | MB369 ↔ MB39 |
| MB289 ↔ MB242 | MB464 ↔ MB573 | MB204 ↔ MB439 | MB458 ↔ MB168 |

Neither candidate reached the 70% screen threshold for the separate 1,280 games.

[Protocol](protocol.md) · [Exact training positions, pairings and native fours](matrix.json) · [Verified league results](verified.json) · [Every league fixture and submitted four](../sketch5-mb-contextual-reply-learning/team-matrices.json)
