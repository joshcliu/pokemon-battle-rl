# Training the proposer on the games it actually reaches

Each learner collected 1,024 complete training games across four original model seeds and two updates. They shared the first 512, then each played the second 512 using its updated policy. The counterfactual arm also played 5,595 native continuations. Search picked the physical move throughout. Zero-update greedy decoding reproduced the incumbent's complete transcript on 20 fixtures.

| Player | First 128 | Second 128 | Pooled score | Change vs joint proposer, points [paired 95%] |
|---|---:|---:|---:|---:|
| Previously confirmed joint proposer | 74.58% | 72.88% | 73.73% | Reference |
| Separate proposer, frozen | 74.58% | 74.58% | 74.58% | +0.85 [-2.88, +4.55] |
| On-policy PPO | 68.17% | 73.04% | 70.60% | -3.12 [-6.70, +0.36] |
| On-policy PPO plus paired native returns | 69.79% | 73.12% | 71.46% | -2.27 [-6.17, +1.43] |

The incremental effect of adding matched terminal feedback was +0.85 [-2.07, +3.90] points. The locked promotion decision was no learner advanced.

| Training actor | Update | Eligible visits | Visits with different executed moves | Changed greedy shortlist on those visits | Mean empirical KL |
|---|---:|---:|---:|---:|---:|
| On-policy PPO | 1 | 3273 | 1074 | 82 | 0.0265 |
| On-policy PPO | 2 | 3227 | 1032 | 214 | 0.0316 |
| On-policy PPO plus paired native returns | 1 | 3273 | 1074 | 84 | 0.0274 |
| On-policy PPO plus paired native returns | 2 | 3236 | 1035 | 202 | 0.0323 |

[Exact training and evaluation teams](teams.md) · [Protocol](protocol.md) · [Every paired full-game result](selection.json) · [Verified league scores](verified.json)
