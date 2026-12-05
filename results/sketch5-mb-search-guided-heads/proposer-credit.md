# What did joint training add to the proposer?

The separately trained proposer scored 71.37% and the jointly trained proposer scored 70.59% with the same frozen search selector on all 640 development games. Their paired difference was **-0.78 points [-3.76, +2.32]**. This follow-up control was scheduled after the jointly trained player cleared 70% on development. It does not enter contender selection or the confirmation decision.

| Opponent | Joint training improved | Joint training worsened | Same outcome |
|---|---:|---:|---:|
| released-bc | 3 | 6 | 119 |
| independent-ppo | 3 | 3 | 122 |
| round2-reference | 3 | 3 | 122 |
| champion-heuristic | 4 | 5 | 119 |
| champion-bc-reply | 4 | 5 | 119 |

[Pairing, seeds and native fours](../sketch5-mb-fallen-allies/frozen-team-matrix.md) · [All paired differences](proposer-credit.json) · [Comparison specification](proposer-credit-lock.json)
