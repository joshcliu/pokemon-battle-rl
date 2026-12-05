# Does increasing the size of the joint PPO update help?

Each multiplier changed the size of PPO's learned residual in joint-command logits. Selection used six unused terminal draws per command from fitting rosters. The two draw sets were disjoint within each trained seed. The table gives the expected conditional branch win score at the four permitted move pairs.

| Multiplier | Calibration score | Reserved fixture score | Calibration KL, nats |
|---:|---:|---:|---:|
| 1 | 54.41% | 47.12% | 0.0005 |
| 4 | 54.60% | 47.21% | 0.0082 |
| 16 | 55.09% | 47.57% | 0.1180 |
| 64 | 55.55% | 48.86% | 0.8793 |

The chosen multiplier was 4. Its gain over ordinary PPO on reserved fitting fixtures was +0.09 percentage points.

The scaling rule fell short of the predeclared gate for playing the 256-game comparison.

[Protocol](protocol.md) · [Per-seed fitting positions and draw IDs](inputs.json) · [Calibration and held-out fitting-fixture results](fit.json) · [Exact full-game matrix](../sketch5-mb-ppo-shortlist/inputs.json) · [Evaluation outcome](selection.json) · [League verification](verified.json)
