# Which training outcomes identify a stronger move?

All 64 positions came from held-out training-validation rosters against the two archived champions. At each position, the baseline was the incumbent’s allied command and all four commands were legal. Equal weight goes to each champion, then to each matchup. Paired 95% intervals resample matchups within champion.

| Method of choosing one allied command | Gain on fresh natural terminal returns, percentage points [95%] |
|---|---:|
| Choose against the top two forecast replies | -0.62 [-5.47, +4.22] |
| Choose against four natural champion replies | +4.84 [+0.31, +10.00] |
| Forced selection minus natural selection | -5.47 [-10.62, -0.47] |
| Choose by the original planner score | +0.00 [+0.00, +0.00] |

For forced selection we used all four terminal draws for each of two individually imposed replies, then weighted the replies by their public forecast probabilities. For natural selection we chose on four draws and tested on the other four, rotating the halves. Both methods were evaluated on the same natural draws. Ties favor the incumbent when it is among the maxima. The two methods have different simulation budgets.

The outcomes describe one intervention on a visited board followed by incumbent play. Full-game evaluation measures what happens when the challenger keeps making its own decisions.

[Moves, teams, lineups and estimates](transfer.json) · [Full-game comparison](README.md)
