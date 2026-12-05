# Does training against forced replies add to natural battle outcomes?

Each measured allied move received eight terminal outcomes with the champion choosing the opening reply naturally. The archive supplied 6,704 of 7,008 outcomes. Sketch5 filled the remaining 304 and reproduced 152 existing outcomes on identical draws.

| Validation policy | Full-game win rate | Change from incumbent, points [paired 95%] |
|---|---:|---:|
| Frozen incumbent | 61.19% | Reference |
| Natural terminal outcomes | 58.02% | -3.17 [-8.60, +2.10] |
| Natural and forced-reply terminal outcomes | 58.02% | -3.17 [-8.60, +1.71] |

With identical inference and model capacity, adding forced-reply training examples changed the 128-game validation score by +0.00 points [-3.90, +3.90].

| Training policy | Branch change against the champion’s natural reply, points [paired 95%] |
|---|---:|
| Opponent-averaged critic | +0.00 [+0.00, +0.00] |
| Reply-conditioned critic | +0.00 [+0.00, +0.00] |
| Natural terminal outcomes | -0.31 [-3.12, +2.19] |
| Natural and forced-reply terminal outcomes | +0.31 [-0.94, +1.88] |

Among 64 held-out positions, 19 had a pair of allied commands whose preference reversed between replies on the first two draws. The same reversal held on both remaining draws at 4 positions.

One repeating case occurred with MB339 against MB445 on turn 2 against champion-heuristic.

| Opposing order | Allied order | Wins on first two / final two draws |
|---|---|---:|
| move protect,switch Charizard | move sludgebomb 1, move dracometeor 1 | 0/2, 0/2 |
| move protect,switch Charizard | move gigadrain 2, move dracometeor 2 | 2/2, 2/2 |
| move earthpower 2,switch Charizard | move sludgebomb 1, move dracometeor 1 | 2/2, 1/2 |
| move earthpower 2,switch Charizard | move gigadrain 2, move dracometeor 2 | 0/2, 0/2 |

Neither candidate gained the one point required for frozen league promotion.

[Protocol](protocol.md) · [Source cells and archived label lookup](inputs.json) · [Exact training teams and native fours](../sketch5-mb-joint-payoff/matrix.json) · [Every natural outcome](natural.json) · [Validation team matrix and scores](selection.json) · [Frozen league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)
