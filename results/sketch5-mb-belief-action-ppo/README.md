# Does predicting the other side help PPO choose the allied move pair?

The public forecaster saw 1,806 positions on 256 fitting matchups. It was assessed on 453 positions on 64 roster-disjoint fixtures. The labels identify a switch or one of four named moves and its observed target for each active opposing Pokémon. They aggregate Mega variants and switch destinations. Turns with only one revealed action contribute a marginal likelihood. Predictions receive the public board and three turns of visible history.

All three PPO arms started with the same pretrained attention block and a zero final score correction. Each arm played 256 full opening games per seed on a schedule drawn from 274 fitting rosters with native BC preview. The plain arm trained on terminal return with its reply features masked. The belief arms continued to fit visible replies and used their forecasts in scoring allied commands. The paired arm added 1,216 archived natural terminal outcomes per seed. Each rollout optimized the choice among the incumbent's eight simulated candidates.

| Challenger | Weighted score, 128 full games | Change vs incumbent, points [paired 95%] |
|---|---:|---:|
| Incumbent | 60.29% | Reference |
| Terminal PPO | 60.29% | +0.00 [-6.33, +6.17] |
| PPO with opponent prediction | 64.92% | +4.63 [-1.63, +10.96] |
| PPO with prediction and paired returns | 60.29% | -0.00 [-8.35, +8.13] |
| Belief PPO guiding simulated replies | 58.83% | -1.46 [-9.33, +6.98] |
| Paired belief PPO guiding simulated replies | 55.58% | -4.71 [-13.96, +4.71] |

| Forecast checkpoint | Joint move-and-target accuracy | Negative log likelihood |
|---|---:|---:|
| Public-mask frequency control | 4.12% | 3.240 |
| Before PPO | 4.62% | 3.956 |
| Belief PPO | 4.69% | 3.139 |
| Paired belief PPO | 5.02% | 3.151 |

The promoted policy scored 60.91% on the frozen 640-game league.

The interval resamples whole reciprocal pairs within frozen opponent and conditions on the four seed checkpoints. The search-guided variants use the same candidate and simulation budgets. They average incumbent and neural reply log probabilities at the first opposing action in modeled worlds.

[Protocol](protocol.md) · [Exact training and evaluation team matrices](inputs.json) · [Training fours and updates](updates/) · [Full-game fours, outcomes, seeds and paired comparisons](selection.json) · [Forecast tests](forecast/) · [Run and budget checks](audit.json) · [Frozen league result](verified.json)
