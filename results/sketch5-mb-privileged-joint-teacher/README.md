# Can a public policy learn our informed planner’s joint moves?

On 32 matched validation games per policy, the public player scored 55.17% and the training-only teacher scored 64.58%. The teacher’s advantage was +9.42 points [-6.50, +25.33]. Each training and validation matchup generated both public and teacher trajectories from the same native preview and random seed.

Training used 1,444 distinct labeled decisions, of which 940 had a shortlist allowing an ally interaction to be identified. The held-out public trajectories contributed 320 boards, including 167 with such a shortlist. Both students see the same public search features. Only the paired student fits the extra part of the forecast that requires knowing both commands jointly.

| Public student | Change in teacher-assessed win probability, points | Choices changed | Full-game league score |
|---|---:|---:|---:|
| Separate allied move embeddings | +0.01 | 4.82% | Below promotion threshold |
| Additional partner interaction | +0.02 | 5.77% | Below promotion threshold |

Teacher-assessed probability is a three-turn model forecast. A measured full-game win rate requires a separate league screen. The students only receive information visible before the two players choose their orders.

[Protocol](protocol.md) · [Exact teams, both native fours and trajectories](data.json) · [Validation and selection](selection.json) · [Verified league scores](verified.json)
