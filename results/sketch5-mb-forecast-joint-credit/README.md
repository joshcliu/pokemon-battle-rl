# Train the allied move pair against a forecast of incoming attacks

The same 155 fitting positions supplied eight matched terminal outcomes for each of four legal allied commands. A clipped, full-information policy update optimized a bounded linear correction to their search scores. The three variants use identical terminal outcomes and move-pair features. Their tactical inputs use a masked forecast, the direct neural forecast, or the incumbent’s public legal reply distribution. All three keep the same eight search candidates, eight worlds and three turns.

| Joint policy | Weighted win rate, 128 full games | Change from incumbent in points [paired 95%] | Greedy gain on 64 held-out positions |
|---|---:|---:|---:|
| Incumbent | 60.29% | Reference | Reference |
| Joint move features | 57.54% | -2.75 [-7.54, +1.96] | +0.16 pp |
| Joint moves with neural forecast | 60.46% | +0.17 [-4.94, +5.04] | +0.00 pp |
| Joint moves with incumbent forecast | 59.08% | -1.21 [-6.56, +4.15] | -0.47 pp |

Full-game intervals resample reciprocal pairs within opponent. The branch diagnostic uses the two champion opponents and incumbent continuations. It tests a single decision per saved position.

No head reached the one-point promotion margin on matched full games.

[Protocol](protocol.md) · [Exact fitting and full-game schedules](inputs.json) · [Matched lineups, scores and transcripts](selection.json) · [Held-out terminal choices](branches.json) · [League outcomes](verified.json)
