# What an allied actor loses when it sees only the opponent’s marginals

On 369 held-out searched positions from 64 fixtures, we compared the incumbent’s joint distribution over visible opposing moves and targets to the product of its two slot marginals. The alternative preserves both marginals, the mass on known orders, and the input available to the existing belief-PPO action head. The replayed game, hidden-world samples and model weights are identical. All estimates use the frozen league opponent weights. Intervals resample entire fixtures within opponent.

| Quantity | Estimate [95%] |
|---|---:|
| Probability mass redistributed, percentage points | 1.00 [0.78, 1.24] |
| Positions where the most likely opposing pair changed, % | 2.24 [0.83, 3.86] |
| Exact-pair accuracy, joint, % | 29.17 [23.79, 35.28] |
| Exact-pair accuracy, independent marginals, % | 29.34 [24.13, 35.23] |
| Paired accuracy difference, percentage points | -0.17 [-1.34, 1.01] |
| Joint minus independent observed log probability, nats | -0.00 [-0.01, 0.01] |

Accuracy uses all 250 turns with both actions publicly revealed. The log-probability comparison conditions on the 250 such turns where the joint model assigned positive mass to the observed pair. The independent distribution can assign probability to pairs that cannot be executed together. This is a forecast diagnostic. Full-game play determines whether adding this information helps PPO.

[Per-turn outcomes](pair-dependence.json) · [Roster matrix and simulation seeds](inputs.json)
