# Training joint move values against specific opposing replies

The training bank contained 155 fitting and 64 roster-disjoint validation positions from games against the two archived champions. All four allied orders were crossed with both public opposing orders. Their four matched draws per cell produced 7,008 finished games.

| Full-game validation policy | Weighted win rate | Change from incumbent, points [paired 95%] |
|---|---:|---:|
| Frozen incumbent | 61.19% | Reference |
| Opponent-averaged critic | 62.73% | +1.54 [-1.71, +5.44] |
| Reply-conditioned critic | 63.54% | +2.35 [-1.63, +6.42] |

Giving the critic the opposing reply during fitting changed full-game validation by +0.81 points [-1.63, +3.25] relative to the averaged critic. At play both have only the public forecast.

| Same-board test on withheld positions | Terminal gain, points [paired 95%] |
|---|---:|
| Averaged critic vs original move | -0.16 [-0.49, +0.00] |
| Conditional critic vs original move | +0.00 [+0.00, +0.00] |
| Choosing on two draws with the reply revealed vs averaged, tested on fresh draws | +0.05 [-2.09, +2.33] |

On the 64 usable validation positions the top two public replies carried 43.5% of forecast probability on average and contained the champion’s executed reply in 30 cases. Training could require both public replies to be legal in the real fixture. Deployment always uses only its public hypotheses.

The independent validation used 64 complete matchups with two simulator repetitions, native BC fours and five opponents. The promotion threshold was one weighted percentage point.

The selected model scored 62.04% on the separate 640-game league.

[Protocol](protocol.md) · [All fitting and branch-validation teams, fours, replies and exclusions](matrix.json) · [Full-game validation team matrix and outcomes](selection.json) · [Frozen league roster pairings](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Held-out payoff comparisons](branches.json) · [Verified league result](verified.json)
