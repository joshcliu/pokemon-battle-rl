# Conservative offline improvement of two PPO proposal slots

The average and lower-percentile rules used the same 48 bootstrapped public action-value fits per original seed. All four policies then played 128 full games with identical native previews. The PPO control was frozen before this panel.

| Policy | Weighted win rate | Change vs 67.92% player, points [paired 95%] | Changed sets / offers | Additional outsiders played |
|---|---:|---:|---:|---:|
| Reference selector | 68.17% | — | 0 / 802 | 0 |
| Coverage-return PPO | 67.52% | -0.65 [-7.15, +5.77] | 165 / 820 | 30 |
| Mean estimated advantage | 66.54% | -1.63 [-9.75, +6.33] | 819 / 838 | 121 |
| Tenth-percentile estimated advantage | 61.10% | -7.06 [-14.46, +0.08] | 643 / 832 | 92 |

Pessimism changed score by -5.44 points [-11.04, +0.08] relative to the same ensemble's mean. It improved 4 fixtures and worsened 11.

Selected for the league: neither fitted value rule.



[Protocol](protocol.md) · [Native branch outcomes and training rosters](../sketch5-mb-champion-proposal-coverage/boards.json) · [Exact matchups and scores](selection.json) · [Team matrix](team-matrix.md) · [League verification](verified.json)
