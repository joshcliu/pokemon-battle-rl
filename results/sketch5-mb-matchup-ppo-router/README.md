# Choosing a PPO-guided planner from the opening matchup

Both fixed policies played the same 640 fitting fixtures, giving the selector both terminal returns on each native starting four. At play time it chooses once from the opening and the chosen planner plays the entire battle. Across 20 verification runs every routed replay matched the selected fixed player's entire transcript.

| Planner | Weighted score on 128 full games | Chose older policy / 128 | Change vs 65.94% fixed player, points [95%] |
|---|---:|---:|---:|
| Older six-order player | 63.29% | Always | — |
| Current PPO proposer | 67.92% | Never | — |
| Clipped PPO opening selector | 68.00% | 30 | +0.08 [-3.98, +4.23] |
| Ridge advantage selector | 68.81% | 65 | +0.90 [-5.27, +7.23] |

Neither selector cleared both fixed players by one percentage point.

[Locked protocol](protocol.md) · [Exact fitting opponents, teams, fours and paired rewards](training-episodes.json) · [Full-game choices and paired intervals](selection.json) · [Native replay parity](parity.json) · [Team matrix and roster slot key](../sketch5-mb-competitive-final-ppo/team-matrix.md) · [League audit](verified.json)
