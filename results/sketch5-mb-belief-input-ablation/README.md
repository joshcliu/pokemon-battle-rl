# Does PPO need the opponent forecast at the moment it acts?

All three arms use the same belief-PPO weights, native lineups, search worlds and joint candidate moves. Only the expected opponent-action embedding delivered to the move scorer changes. This post-selection diagnostic reuses the 128 validation games on which belief PPO qualified for the frozen league.

| Forecast input | Weighted score | Change vs original, points [paired 95%] | Different transcripts / 128 | Improved / worsened outcomes |
|---|---:|---:|---:|---:|
| Current public board | 64.92% | Reference | — | — |
| All zeros | 64.19% | -0.73 [-2.19, +0.00] | 4 | 0 / 1 |
| Mean on fitting positions | 64.92% | +0.00 [+0.00, +0.00] | 2 | 0 / 0 |

A matching transcript means the two policies submitted identical actions throughout the entire battle. The comparison keeps the shared representation learned with the auxiliary forecast loss. A separately trained auxiliary-loss ablation is needed to isolate the effect of that training signal.

[Prespecified comparison](protocol.md) · [Exact roster pairs, checkpoints and constant embeddings](inputs.json) · [Individual lineups, outcomes and transcript hashes](comparison.json)
