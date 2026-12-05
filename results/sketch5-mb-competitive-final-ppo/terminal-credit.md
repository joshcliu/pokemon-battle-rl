# How much information does a terminal rollout give joint PPO?

For each held-out position, the three joint commands start with the same game randomness. A draw is informative when different commands lead to different terminal scores for that draw. Choose with one to five draws, break ties toward the incumbent, and score on the unused draws. Every possible split is included. The interval resamples positions within each champion. This analysis uses privileged simulator access to estimate a training signal; the player has no access to these outcomes during a match.

| Positions | Draws used to choose | Overrides | Gain on unused draws, points [95%] | Gain requiring two extra wins, points [95%] |
|---|---:|---:|---:|---:|
| Uniform | 1 | 13.2% | +2.36 [+0.07, +5.07] | +0.00 [+0.00, +0.00] |
| Uniform | 2 | 20.3% | +3.96 [+0.73, +7.85] | +0.76 [-0.07, +1.88] |
| Uniform | 3 | 25.4% | +5.35 [+1.46, +9.97] | +1.84 [+0.03, +4.31] |
| Uniform | 4 | 29.9% | +6.53 [+2.01, +11.81] | +3.19 [+0.35, +6.94] |
| Uniform | 5 | 33.3% | +6.94 [+2.08, +12.50] | +5.21 [+1.04, +10.42] |
| Targeted | 1 | 17.0% | +2.71 [-0.07, +5.83] | +0.00 [+0.00, +0.00] |
| Targeted | 2 | 25.6% | +5.24 [+1.11, +9.93] | +0.94 [-0.14, +2.29] |
| Targeted | 3 | 30.9% | +7.12 [+2.19, +12.60] | +2.88 [+0.35, +6.08] |
| Targeted | 4 | 34.4% | +8.19 [+2.85, +14.10] | +5.28 [+1.32, +10.07] |
| Targeted | 5 | 36.5% | +8.68 [+2.78, +14.93] | +6.94 [+1.74, +12.85] |

On uniform positions, 82 of 288 matched random draws produced different outcomes across the three orders. On 19 of 48 boards all three orders had the same outcome on each of the six draws.

On targeted positions, 103 of 288 matched random draws produced different outcomes across the three orders. On 14 of 48 boards all three orders had the same outcome on each of the six draws.

The tables measure selection among three specified moves at one restored position. More draws per position and more distinct fitting positions trade off under a fixed simulation budget. The independent full-game evaluation measures what the learned policy can recover from its public observation.

[Source outcomes](returns.json) · [Terminal estimates](terminal-credit.json) · [Full-game PPO comparison](README.md)
