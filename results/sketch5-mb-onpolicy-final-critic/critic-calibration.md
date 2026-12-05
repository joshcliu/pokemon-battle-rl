# Do the two trained critics predict held-out game outcomes?

Both critics and the initial search estimate score the same boards from the fixed slot-averaged player's held-out trajectories. Each game first averages its decision errors so long games do not get extra weight. The value target is the terminal outcome under that fixed continuation. A critic trained under its own stochastic policy may face a different continuation at deployment.

| Held-out trajectory | Games with a prediction | Search Brier | Detached Brier | Shared Brier | Shared minus detached [paired 95%] |
|---|---:|---:|---:|---:|---:|
| All | 128 | 0.1443 | 0.1457 | 0.1458 | +0.0001 [-0.0001, +0.0003] |
| Opening | 128 | 0.2135 | 0.2326 | 0.2324 | -0.0002 [-0.0007, +0.0003] |
| Last | 128 | 0.0383 | 0.0460 | 0.0461 | +0.0001 [-0.0000, +0.0002] |

All 128 full-game transcripts matched the baseline. The audit covers 940 searchable decisions. Opening and last refer to the first and last decisions with three eligible commands. Lower Brier scores indicate more accurate win probabilities. The interval resamples reciprocal roster pairs within each opponent.

[Every prediction, outcome, fixture and digest](critic-calibration.json) · [PPO training and full-game results](README.md)
