# Did auxiliary supervision change prediction on unseen positions?

These are the 453 public positions on roster-disjoint validation fixtures. Likelihood includes partially observed turns. Exact-pair accuracy includes the 251 turns when both opposing commands were revealed. The five opponent types receive their league weights. Each entry averages the four trained checkpoints.

| PPO training condition | Negative log likelihood | Exact-pair accuracy |
|---|---:|---:|
| Terminal PPO | 4.001 | 4.67% |
| Auxiliary loss only | 3.130 | 4.89% |
| Forecast input only | 3.824 | 4.19% |
| Both | 3.139 | 4.69% |

[Per-seed results by opponent](forecast/) · [Fresh full-game factorial](README.md)
