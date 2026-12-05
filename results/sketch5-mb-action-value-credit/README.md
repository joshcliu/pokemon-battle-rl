# Action-dependent credit for the joint PPO actor

The fitting set contains 5,721 executed joint choices in 768 distinct native games. Each terminal predictor scored matchups excluded from its own fit. The inverse-probability cap applied to 138 logged actions. All four seed-specific transformers trained on the pooled fitting experience. The two arms used identical sampling, checkpoints and updates.

| Training credit | Held-fold Brier on executed moves | Weighted score on 128 full games | Change from fixed policy, points [paired 95%] | Executed overrides / final choices |
|---|---:|---:|---:|---:|
| Fixed slot-averaged search | — | 69.96% | — | — |
| State-value baseline | 0.1359 | 68.25% | -1.71 [-7.23, +3.65] | 273 / 978 |
| Action-value baseline | 0.1363 | 68.25% | -1.71 [-7.23, +3.65] | 279 / 984 |

Letting the terminal critic depend on the candidate commands changed full-game score by +0.00 points [+0.00, +0.00]. It improved 0 fixtures and worsened 0. Each game started at native preview.

Cross-fitting separates a target from its own terminal outcome model. The exploration distribution comes from the archived stochastic policy. Outcome estimates include the choices the logged policy made later in the battle. The actor sees no fitted terminal critic at deployment.

Neither actor cleared the one-point full-game promotion threshold.

[Protocol](protocol.md) · [Cross-fitted critics and fold sizes](critics.json) · [Full-game outcomes and native fours](selection.json) · [Exact evaluation teams](team-matrix.md) · [Source training rosters and reward per episode](../sketch5-mb-onpolicy-final-critic/training.json) · [League verification](verified.json)
