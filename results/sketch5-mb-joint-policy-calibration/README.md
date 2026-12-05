# Joint policy calibration from full-game wins

Three generations of episodic policy search adjusted two settings. One scales the transformer’s contribution to the ranking of our allied commands. The other scales the learned correction to opposing move probabilities. Each generation evaluated eight settings on 32 common fitting matchups. All rewards were terminal battle outcomes. A separate validation panel tested which setting accounted for the change.

| Validation policy | Allied scale | Opposing scale | Weighted win score |
|---|---:|---:|---:|
| Incumbent | 1.000 | 1.000 | 59.48% |
| Change allied prior only | 0.844 | 1.000 | 58.75% |
| Change opposing replies only | 1.000 | 0.777 | 59.23% |
| Change both | 0.844 | 0.777 | 59.31% |

| Contrast | Change in percentage points [paired 95%] |
|---|---:|
| Allied change | -0.73 [-2.19, +0.00] |
| Opposing change | -0.25 [-5.04, +4.46] |
| Both changes | -0.17 [-5.69, +5.44] |
| Both minus the sum of separate gains | +0.81 [-1.46, +3.65] |

The validation comparison covers 64 roster-disjoint matchups and two fresh simulator seeds per matchup. Uncertainty resamples whole matchups within each opponent.

The jointly selected settings did not reach the one-point validation threshold for a league screen.

Fitting resumed after a simulated BC continuation proposed two incompatible passes. The existing planner fallback handled 5 such forecast requests during the resumed run. Completed games were retained. The league evaluator uses the original frozen opponents. [Recovery record](training-recovery.json)

[Fixed training design](protocol.md) · [Validation team matrix, seeds and paired results](factorial.json) · [League result](verified.json) · [Development teams and lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)
