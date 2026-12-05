# Sharing terminal credit across PPO backbones

Each allocation used 2,175 native training continuations. Separate heads saw only their own backbone’s boards. The shared head saw all four backbones’ fitting boards, and the partially shared wide treatment added a regularized residual for each backbone. Scores cover the same four battle policies and native BC previews. A shared head is one fit across those policies.

| Training | First 128 games | Second 128 games | Pooled weighted score | Change vs original, points [paired 95%] |
|---|---:|---:|---:|---:|
| Original proposer and search | 64.35% | 69.31% | 66.83% | Reference |
| Wide, separate heads | 62.00% | 66.79% | 64.40% | -2.44 [-5.60, +0.73] |
| Precise, separate heads | 63.54% | 66.62% | 65.08% | -1.75 [-5.41, +1.91] |
| Wide, shared head | 63.54% | 66.88% | 65.21% | -1.63 [-4.39, +1.14] |
| Precise, shared head | 62.65% | 68.50% | 65.57% | -1.26 [-4.51, +1.99] |
| Wide, shared head plus residuals | 62.73% | 64.52% | 63.62% | -3.21 [-6.05, -0.41] |

At fixed wide labels, pooling changed score by +0.81 [-2.80, +4.43] points. At fixed precise labels the change was +0.49 [-3.36, +4.23] points. Allowing seed-specific residuals changed the wide shared score by -1.58 [-5.03, +1.95] points.

On 80 held training-roster positions, a head fitted exclusively on the other three backbones changed held terminal gain by -0.73 [-3.49, +1.84] points relative to the original per-seed head.

The locked selection decision was no candidate advanced.

[Protocol](protocol.md) · [All scores and paired comparisons](selection.json) · [Exact games, teams and native lineups](../sketch5-mb-rollout-precision/teams.md) · [Cross-backbone diagnostic](transfer.json)
