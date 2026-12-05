# Do the additional commands offer repeatable wins?

Each of the 64 held boards came from a separate game against one of the two search champions. Three simulator draws selected a command; three other draws scored it. Every balanced split was used. The last row measures the opportunity in the whole six-proposal pool. It allows four extra choices compared with a deployable pair.

| Candidates offered alongside the reference order | Gain vs reference, points [95%] | Difference vs original two proposals, points [95%] |
|---|---:|---:|
| Original two proposals | +0.52 [-1.69, +3.36] | +0.00 [+0.00, +0.00] |
| Frozen diversity rule | +5.10 [-0.05, +11.28] | +4.58 [-0.16, +10.29] |
| Mean-return PPO | +2.03 [-1.33, +6.48] | +1.51 [-0.57, +5.00] |
| Coverage-return PPO | +1.35 [-1.67, +4.97] | +0.83 [-1.15, +3.44] |
| All six available to the learner | +8.31 [+2.29, +15.05] | +7.79 [+2.32, +14.01] |

The examples use the first locked novel command with a positive first-half gain for each available direction on the independent second half.

| Our team / their team | Opponent and turn | Reference | Additional candidate | First three / independent three, points |
|---|---|---|---|---:|
| MB29 / MB198 | champion-heuristic, turn 2 | move rockslide, move trailblaze 2 | move poisonjab 2, move liquidation 1 | +100 / +100 |
| MB73 / MB556 | champion-heuristic, turn 2 | move leafstorm 2, move wavecrash mega 2 | switch Archaludon, move wavecrash mega 2 | +67 / -100 |

[All commands and per-draw scores](pool-audit.json) · [Full-game league experiment](README.md)
