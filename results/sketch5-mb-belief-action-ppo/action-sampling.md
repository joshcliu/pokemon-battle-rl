# Does sampling allied commands improve their measured win score?

Each cell measures expected terminal win score relative to the deployed greedy incumbent on 64 held-out positions. Each of the four candidate commands has eight matched terminal draws. Sampling at half the training temperature squares and renormalizes the saved action probabilities. Here only the first command changes, followed by incumbent play. These are diagnostics on the four measured commands.

| Policy | Greedy | Half temperature | Training temperature |
|---|---:|---:|---:|
| Incumbent | +0.00 [+0.00, +0.00] | -0.64 [-1.87, +0.59] | -1.30 [-3.33, +0.77] |
| Terminal PPO | -1.88 [-4.38, +0.00] | -1.02 [-2.89, +0.59] | -1.29 [-3.58, +0.85] |
| Belief PPO | -2.03 [-4.38, -0.16] | -1.37 [-3.52, +0.39] | -1.38 [-3.70, +0.75] |
| Paired belief PPO | -0.31 [-0.78, +0.00] | -0.58 [-1.97, +0.79] | -1.19 [-3.33, +0.95] |

Units are win percentage points. Intervals resample whole fixtures within the two archived champions. The main full-game evaluation uses greedy moves from the full eight-candidate shortlist.

[Exact outcomes and paired estimates](action-sampling.json) · [Training curves](branch-learning.md)
