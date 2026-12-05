# Learning search leaf values from actual terminal outcomes

All 160 boards were replayed. On 160 boards, every measured move completed all eight public simulated worlds. The source experiment completed 6,660 natural terminal continuations. Only four draws per fitting action trained the new features and set their mixing weights.

| Leaf evaluator | Weighted score on 128 full games | Paired change vs parent, points [95%] | Held-board terminal gain, points [95%] |
|---|---:|---:|---:|
| Frozen 23 features | 62.48% | Reference | Reference |
| Recalibrated 23 features | 60.21% | -2.27 [-7.15, +1.79] | +0.00 [+0.00, +0.00] |
| Recalibrated features plus reserve matchups | 62.56% | +0.08 [-3.08, +3.25] | +0.00 [+0.00, +0.00] |

Adding reserve matchup features beyond recalibration changed full-game score by +2.35 [-3.08, +7.96] points. The full-game comparison uses the original eight proposals and actual native fours in every arm.

| Seed | Mixing weight for original features | Mixing weight with reserve features |
|---:|---:|---:|
| 2 | 1.0 | 0.0 |
| 3 | 0.0 | 1.0 |
| 4 | 0.0 | 0.0 |
| 5 | 0.0 | 0.0 |

Neither learned leaf evaluator cleared the one-point threshold for a frozen league run.

[Protocol](protocol.md) · [Exact teams and fours](../sketch5-mb-ppo-alternative-moves/team-matrix.md) · [All full-game results](selection.json) · [Independent terminal draws](branches.json) · [League audit](verified.json)
