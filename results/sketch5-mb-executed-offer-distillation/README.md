# Can the transformer learn a better proposal from executed terminal returns?

The public and transformer policies used the same 883 restored training boards (224, 219, 216, 224 by seed), physical final orders and common-random outcomes. The two policies differ in whether the final transformer block and its joint-action head received gradients. Their test games use the same native preview, eight candidates, eight worlds and three turns.

| Player | Full-game score | Change vs original, points [paired 95%] | Changed shortlists / eligible requests |
|---|---:|---:|---:|
| Previously confirmed joint proposer | 64.27% | Reference | — |
| On-policy paired PPO | 63.38% | -0.90 [-5.69, +3.81] | — |
| Public features with regularized improvement | 63.54% | -0.73 [-3.17, +1.71] | 30 / 828 |
| Public features and fine-tuned transformer | 64.35% | +0.08 [-3.08, +3.25] | 30 / 829 |

Fine-tuning the transformer changed full-game score by +0.81 [+0.00, +2.44] points against the public-only learner. The promotion decision was no learner advanced.

[Protocol](protocol.md) · [All teams and native lineups](team-matrix.md) · [Every paired outcome](selection.json) · [On-policy source games](../sketch5-mb-onpolicy-search-credit/teams.md)
