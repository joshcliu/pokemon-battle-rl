# Learning the mandatory replacement after a knockout

The incumbent encountered 428 meaningful replacement decisions across 384 fresh games. One decision per eligible game supplied 300 fitting and 58 separate validation positions. Four independent draws per legal candidate produced 2,864 terminal outcomes.

| Full-game validation policy | Weighted win rate | Change from incumbent, points [paired 95%] | Changed / eligible |
|---|---:|---:|---:|
| Frozen incumbent | 61.19% | Reference | — |
| Frozen post-entry value | 61.83% | +0.65 [-2.52, +3.81] | 18/137 |
| Terminal-return replacement critic | 62.73% | +1.54 [-2.52, +6.00] | 29/138 |

| On held-out replacement positions | Terminal gain, points [paired 95%] |
|---|---:|
| Frozen post-entry value | +2.26 [+0.00, +6.32] |
| Terminal-return replacement critic | +0.81 [+0.00, +2.44] |
| Learned minus frozen | -1.44 [-5.87, +1.62] |
| Choose on two draws and test on two fresh draws | +4.86 [-0.24, +10.77] |

The frozen value scored the projected board immediately after sending each reserve in. The learned critic used measured differences in terminal wins, transformer representations and public matchup features. Every ordinary battle action and the native BC preview came from the incumbent.

The promoted policy scored 63.29% on the 640-game frozen league.

[Protocol](protocol.md) · [Exact training and validation teams, native fours, and replacement options](matrix.json) · [Paired validation games](selection.json) · [Exact league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Branch outcomes](branches.json) · [Verified league result](verified.json)
