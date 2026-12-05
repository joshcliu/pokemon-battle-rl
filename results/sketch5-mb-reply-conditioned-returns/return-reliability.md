# Can an apparent allied improvement repeat on an independent draw?

Within each board a draw compares both allied orders with matched randomness. To score a one-draw update, select the alternative only if it beats the original on draw one, evaluate it on draw two, and reverse the roles. The candidate alternative was originally suggested by the informed planner. The fresh-draw comparison uses natural opposing replies.

| Boards | Count | Always take alternative, points [95%] | Select on one draw and evaluate on the other, points [95%] | Fraction of draws separating the actions |
|---|---:|---:|---:|---:|
| Fitting | 128 | +10.94 [+4.28, +17.94] | +6.66 [+1.99, +11.77] | 26.57% |
| Held-out | 32 | -0.33 [-9.75, +8.92] | -1.46 [-4.38, +0.00] | 18.50% |
| Held-out, smaller informed forecast gain | 21 | -4.38 [-14.44, +6.32] | -1.94 [-5.83, +0.00] | 17.57% |
| Held-out, larger informed forecast gain | 11 | +6.98 [-1.94, +17.05] | +0.00 [+0.00, +0.00] | 10.87% |

The forecast-gain cutoffs are the fitting-board median within each opponent. Intervals resample complete boards within opponent. Both held-out subsets are small. [Exact paired draws](returns.json) · [Full-game evaluation](README.md)
