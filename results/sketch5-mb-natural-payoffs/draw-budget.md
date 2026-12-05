# How many natural continuation draws help choose a joint move?

Each of 64 held-out positions has four allied commands. Choose a command using one, two or four natural terminal draws per command, then score it on the same four unused draws across all methods. Rotate the two sets of four and average over every eligible subset. Ties favor the incumbent if its move shares the highest score. A draw scores half a win.

| Number of selection draws per command | Terminal gain over the incumbent command, points [paired 95%] |
|---:|---:|
| 1 | +3.16 [+0.27, +6.72] |
| 2 | +3.91 [+0.21, +8.26] |
| 4 | +4.84 [+0.31, +10.00] |

Moving from one to four continuation draws per command changed the paired score by +1.68 points [-0.31, +3.87]. The interval resamples whole matchups within opponent. Reusing different subsets of one position never adds independent matchups to that interval.

These estimates measure label quality on the visited position. Learning a policy for new positions requires a separate comparison on full games.

[All draws and paired estimates](draw-budget.json) · [Exact teams and four commands at each position](../sketch5-mb-joint-payoff/matrix.json) · [Forced and natural replies](transfer.md)
