# PPO learns which searched joint move to execute

The 65.94% player generated all openings and continued every terminal branch. Each arm trained on 160 positions from the same champion games and 1,920 terminal outcomes. The separate 48 validation matchups supply six draws per move. Shared positions were reused, for 5,016 actual terminal games across fitting and validation.

| Player | Weighted full-game score on 128 games | Change vs incumbent, points [paired 95%] | Actual overrides / eligible turns |
|---|---:|---:|---:|
| Frozen 65.94% incumbent | 67.92% | Reference | Reference |
| Uniform-turn PPO | 67.02% | -0.90 [-5.60, +3.73] | 139 / 999 |
| Partner-sensitive-turn PPO | 66.29% | -1.63 [-4.71, +1.37] | 150 / 971 |

Targeted minus uniform training changed weighted full-game score by -0.73 [-4.79, +3.33] points. It improved 3 fixtures and worsened 4.

| Held-out champion boards | Uniform PPO vs incumbent | Targeted PPO vs incumbent | Targeted minus uniform | Choose on three terminal draws, score on the other three |
|---|---:|---:|---:|---:|
| uniform | -0.69 [-3.47, +1.39] | -0.35 [-2.78, +1.39] | +0.35 [-1.39, +2.08] | +5.35 [+1.49, +10.00] |
| targeted | -0.69 [-1.74, +0.00] | +1.04 [-0.35, +3.12] | +1.74 [+0.35, +3.82] | +7.12 [+2.19, +12.64] |

On 160 fitting games, uniform sampling found 29 qualifying partner reversals and targeted sampling found 104. The two arms chose the same turn in 28 games.

On 48 validation games, uniform sampling found 7 qualifying partner reversals and targeted sampling found 26. The two arms chose the same turn in 12 games.

Neither challenger met the one-point full-game promotion threshold.

[Protocol](protocol.md) · [Exact full-game teams and lineups](team-matrix.md) · [Training matchups, actions and fours](boards.json) · [Full-game outcomes and paired intervals](selection.json) · [League verification](verified.json)
