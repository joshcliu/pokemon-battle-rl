# Do our opponents respond strategically to our move distribution?

We used eight world slots to estimate the payoffs of the same eight allied commands against alternative opposing replies. Six slots formed three pairs with shared teams and randomness. Two slots retained the heuristic opponent. The strategic rule tilted the reply probabilities toward worse outcomes for our mixed policy, paying a penalty for moving away from the public prior. The same opposing distribution applied to every candidate allied move.

Training on 155 measured positions selected inverse temperatures 4, 4, 16, 8 for seeds 2–5. Zero keeps the original probabilities within a paired world.

| Held-out comparison | Change in greedy terminal win score, points [95%] |
|---|---:|
| Fixed probabilities vs original incumbent | -0.62 [-3.44, +1.72] |
| Strategic response vs original incumbent | -0.62 [-3.44, +1.72] |
| Strategic vs fixed, identical simulations | +0.00 [+0.00, +0.00] |

The strategic calculation changed the selected move on 1.25% of measured positions relative to fixed probabilities. The comparison covered 64 of 64 held-out boards, each with eight matched terminal draws for four commands. The intervals resample complete fixtures within each of the two champion opponents.

The strategic policy missed the branch gate for the full-game evaluation.

[Locked protocol](protocol.md) · [Exact fixtures and roster assignments](inputs.json) · [Fitted temperatures](models.json) · [Held-out moves and terminal scores](branches.json)
