# Does counterfactual training help two allied Pokémon coordinate?

The incumbent scored **63.29%**, the shared per-Pokémon correction scored **58.24%**, and the correction with a partner interaction scored **58.59%**. Each policy played the same 640 games from native team preview. Adding the interaction changed the weighted win rate by +0.35 [-2.34, +3.14] percentage points.

| Candidate | Frozen league | Change from incumbent, points [paired 95%] |
|---|---:|---:|
| Incumbent modal-reply planner | 63.29% | Reference |
| Shared allied correction | 58.24% | -5.05 [-8.11, -2.03] |
| Shared plus partner interaction | 58.59% | -4.70 [-8.01, -1.41] |

## What each Pokémon learns

From the same public board, vary each ally between two candidate commands. The shared correction learns whether changing a move increases eventual wins on average over the two partner moves. The interaction learns how much that advantage depends on the partner’s move. Both use the incumbent transformer’s frozen per-command representations and the same eight matched battle draws per four-command set. The learned value corrections affect the final joint command. All other turns retain the incumbent decision.

Across 136 preview-to-finish training-roster fixtures, 521 of 1,256 decision requests (41.48%) offered all four combinations in the eight-move shortlist. The two sampling rules produced 174 distinct fitting sets and 70 validation sets. They selected the same set 26 times. The 7,808 terminal games contain four commands per set and eight draws per command. Training and validation use disjoint rosters.

| Roster-disjoint branch evaluation | Unique sets | First-half preference reversals | Repeated on independent draws | Choices changed by interaction |
|---|---:|---:|---:|---:|
| All | 70 | 14 | 4 | 15 |
| Targeted | 40 | 10 | 3 | 5 |
| Random | 40 | 4 | 1 | 10 |

When the two move selectors could learn directly on four draws of each validation position and were scored on four fresh draws, choosing a complete pair gained +5.47 branch-win points relative to the incumbent. Choosing the two commands from their marginal values gained +5.47 points. The direct comparison was +0.00 points [-2.03, +1.88]. Both halves were used in turn. This diagnostic can use outcomes from the same board during selection. The deployed heads must generalize to unseen boards.

## One crossed battle position

MB352 fielded Sneasler and Dragonite against Milotic and Staraptor on MB562 on turn 2. The opponent was champion-bc-reply, checkpoint seed 5, battle seed 1859271128. The first row is the incumbent move. Entries count wins with half credit for draws in each independent group of four terminal games.

| Left command | Right command | First four | Second four |
|---|---|---:|---:|
| move direclaw 1 | move thunderbolt mega 1 | 3/4 | 3/4 |
| move direclaw 1 | move thunderbolt 2 | 1/4 | 2/4 |
| move direclaw 2 | move thunderbolt mega 1 | 2/4 | 1/4 |
| move direclaw 2 | move thunderbolt 2 | 2/4 | 3/4 |

The illustration uses the first validation fixture in index order with a strict preference reversal in the same direction in both halves.

## Opponents and teams

| Opponent | Weight | Incumbent wins | Shared wins | Shared plus interaction wins |
|---|---:|---:|---:|---:|
| champion-bc-reply | 32.50% | 70/128 | 65/128 | 64/128 |
| champion-heuristic | 32.50% | 73/128 | 61/128 | 63/128 |
| independent-ppo | 11.67% | 101/128 | 97/128 | 100/128 |
| released-bc | 11.67% | 111/128 | 106/128 | 105/128 |
| round2-reference | 11.67% | 84/128 | 85/128 | 84/128 |

Both archived champions supplied training opponents. Each received 48 fitting and 20 validation fixtures. The frozen screen used 16 reciprocal matchup pairs, checkpoint seeds 2–5 and all five original opponents. The search budget was eight joint candidates, eight hypothetical worlds and three turns. A draw counts as half a win in each weighted score.

Each of these roster pairs played in both directions, with both sides selecting four using native BC preview.

| Matchup | Matchup | Matchup | Matchup |
|---|---|---|---|
| MB449 ↔ MB125 | MB124 ↔ MB220 | MB228 ↔ MB52 | MB194 ↔ MB514 |
| MB541 ↔ MB423 | MB183 ↔ MB316 | MB432 ↔ MB504 | MB385 ↔ MB15 |
| MB23 ↔ MB299 | MB2 ↔ MB550 | MB264 ↔ MB249 | MB369 ↔ MB39 |
| MB289 ↔ MB242 | MB464 ↔ MB573 | MB204 ↔ MB439 | MB458 ↔ MB168 |

Both scores fell below the 70% development threshold for opening the separate 1,280-game confirmation.

## How to spend the simulation budget

With 2,784 terminal games per condition, we compared 87 fitting positions with eight draws per move against 174 positions with four draws per move. Across eight retrospective allocations the wider position sample changed held-out branch-win probability for the partner head by +0.45 points [-0.47, +1.41]. The interval resamples validation matchups conditional on these allocations. [Budget comparison and assignments](allocation.json)

## Which opposing moves could a joint critic train against?

On 996 earlier public-response validation decisions, the opponent’s actual order was the most probable pair 35.09% of the time. It appeared among the first two pairs 52.61% of the time and among the first three 60.53%. Each probability averages over the eight public hypothetical worlds. These are opponent predictions on a separate decision bank. A next experiment could cross two of our candidate pairs with the two leading opposing replies, measure all four terminal outcomes, and train the actor on wins conditional on the opposing reply. [Exact top-k coverage by opponent](reply-options.json)

Simply dividing the same search budget between the top two replies changed full-game validation score from 58.10% to 54.04% on fresh seeds. This comparison kept the incumbent value function. [Matched games and selection decision](../sketch5-mb-two-reply-planning/README.md)

[Prespecified protocol](protocol.md) · [Exact training, validation, seats and starting fours](collection.json) · [Eligible actions and branch outcomes on validation](validation.json) · [Frozen league team matrix and fours](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Full-game scores and paired intervals](verified.json) · [Independent-draw diagnostics](audit.json)
