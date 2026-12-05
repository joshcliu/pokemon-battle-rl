# Replicating the proposer without a learned final chooser

The two new 128-game panels use 128 different unordered team pairs and exclude all 248 distinct pairings from the preceding two 256-game studies. They use the same 58-roster selection bank. We held the eight-slot search procedure and all four frozen PPO backbones fixed.

| Proposer | First 128 | Second 128 | Pooled score | Difference vs original, points [95%] |
|---|---:|---:|---:|---:|
| Incumbent | 63.63% | 61.19% | 62.41% | Reference |
| Expanded jointly fitted proposer | 62.98% | 62.65% | 62.81% | +0.41 [-2.89, +3.66] |
| Expanded separately fitted proposer | 61.44% | 64.27% | 62.85% | +0.45 [-2.96, +3.90] |

The separate-minus-joint proposer effect was +0.04 [-1.99, +2.07] points on this prospective replication. The solely eligible separate proposer **did not advance** under its locked rule.

[Protocol](protocol.md) · [All 256 games and native fours](teams.md) · [Original post-selection component test](../sketch5-mb-expanded-separate-components/README.md)
