# Did PPO learn better individual moves or better combinations?

Each of the 64 held-out positions has a complete two-by-two set of legal allied commands. For each checkpoint, we kept each ally's two probabilities fixed and multiplied them to get an independent distribution. The difference between the real joint distribution and that independent distribution isolates dependence between the two choices. Weighting by measured terminal wins makes the two terms add up to the actor's change in expected branch win rate.

| Training | Gain from changed individual probabilities, points [paired 95%] | Gain from changed dependence, points [paired 95%] |
|---|---:|---:|
| Equal-budget terminal PPO | +0.022 [-0.054, +0.106] | +0.003 [-0.004, +0.012] |
| PPO with paired returns | +0.044 [-0.027, +0.116] | +0.004 [-0.001, +0.010] |
| Short terminal PPO | +0.027 [-0.052, +0.109] | +0.003 [-0.003, +0.011] |

The starting actor put a mean of 65.8% probability on its most likely command pair within these four options. In a separate check, we fitted joint and additive action values on four terminal draws and compared their choices on the other four. Across all 70 splits, allowing a partner interaction changed the chosen pair 13.8% of the time. Its out-of-sample win-score gain was +0.366 [-0.540, +1.406] percentage points.

All comparisons share terminal randomness and use the incumbent for later moves. The intervals resample whole fixtures within each of the two archived opponents. These conditional move comparisons complement the five-opponent full-game evaluation.

[Per-position decomposition, all four checkpoints and exact team pairs](partner-credit.json) · [Learning curves](learning.md) · [Full-game results](README.md)
