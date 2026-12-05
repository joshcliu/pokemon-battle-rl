# Learning which simulated turn matters for a joint move

All arms used identical proposed joint moves, forecast worlds and frozen leaf values. Only the contribution of the three simulated turns changed. The fitted rules trained on naturally continued terminal wins from 155 positions and were checked on 64 separate positions.

| Policy | Weighted score on 128 full games | Full-game change, points [paired 95%] | Held-out branch change, points |
|---|---:|---:|---:|
| Incumbent’s 45/30/25 weighting | 61.19% | Reference | Reference |
| Learned constant weights | 61.19% | +0.00 [-4.06, +4.06] | -0.62 |
| Learned action-dependent weights | 59.73% | -1.46 [-6.81, +3.90] | -0.16 |
| Third simulated turn only | 58.92% | -2.27 [-9.81, +5.52] | +0.62 |

No rule gained the full point required for league promotion.

[Protocol](protocol.md) · [Exact training teams and lineups](../sketch5-mb-joint-payoff/matrix.json) · [Exact validation games, fours and seeds](selection.json) · [League fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)
