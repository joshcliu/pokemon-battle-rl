# Where the two deployed players submit different joint orders

At the same recorded turn we compared the orders played by the 63.94% incumbent and the 65.94% challenger. Each move was followed by the same frozen six-order continuation policy under six matched draws. In this diagnostic, the selector sees three terminal draws and defaults to the challenger in a tie. It is scored on the other three. Both players use public information for their own decisions. Inspecting both search outputs is an offline diagnostic and requires more work than the league's single search budget.

| Split | Different orders / boards | Gain from selection vs always using the challenger, points [95%] | Always using the incumbent minus the challenger |
|---|---:|---:|---:|
| Fitting | 69 / 128 | +0.84 [-0.38, +2.56] | -1.81 [-5.05, +1.19] |
| Held-out | 14 / 32 | -0.05 [-0.98, +0.76] | -3.68 [-7.68, +0.54] |

The comparison is conditional on these incumbent-visited positions. It describes the potential for choosing between two executed orders under the same continuation. A deployable choice rule would need to work from public observations under the normal compute budget and be tested from preview on fresh teams.

[Every team, move and matched outcome](executed-disagreements.json) · [Joint proposal credit](credit.md) · [Frozen league and exact teams](../sketch5-mb-ppo-alternative-moves/league-comparison.md)
