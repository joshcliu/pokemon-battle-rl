# Did the PPO updates move probability toward winning move pairs?

At each checkpoint, we scored the same four legal commands on 64 positions drawn from 40 held-out fixtures against the two archived champions. Each command had eight matched continuations to the end of battle. We conditioned the proposal on these four moves at its training temperature. The value below is the change in expected branch win score from sampling that proposal, with equal weight per opponent and fixture. The incumbent played every continuation after the measured command.

| PPO update | Terminal PPO, points | PPO with paired returns, points | Short PPO, points |
|---:|---:|---:|---:|
| 1 | +0.03 | +0.04 | +0.03 |
| 2 | +0.05 | +0.05 | +0.04 |
| 3 | +0.03 | +0.04 | +0.03 |
| 4 | +0.03 | +0.05 | +0.03 |

## Final checkpoint

| Training | Change in sampled branch win score, points [paired 95%] | Greedy decisions changed | Probability mass moved |
|---|---:|---:|---:|
| Equal-budget terminal PPO | +0.03 [-0.05, +0.11] | 0.0% | 1.0% |
| PPO with paired returns | +0.05 [-0.02, +0.12] | 0.0% | 1.0% |
| Short terminal PPO | +0.03 [-0.04, +0.11] | 0.0% | 1.0% |

Probability mass moved is the total variation distance from the starting actor. Intervals resample whole fixtures within opponent, conditional on the observed draws and four trained seeds. Full-game evaluation starts at preview and allows the actor to change every turn.

[Full-game results](README.md) · [Per-update probabilities, teams and measured returns](learning/)
