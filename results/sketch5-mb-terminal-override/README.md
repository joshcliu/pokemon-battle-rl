# When PPO and search disagree on a doubles move

Search and the fully trained PPO actor proposed different move pairs in 220 of 320 fitting games and 59 of 80 held-out games. We sampled one disagreement per such game and played 2,704 native terminal continuations. Both learners used the same outcomes. The two allied Pokémon were scored and moved together. BC chose the opening four for every player.

| Final joint-order policy | Held-board change vs search, points [95%] | Full games from preview | Full-game change vs search, points [95%] | PPO orders accepted/offered |
|---|---:|---:|---:|---:|
| Slot-averaged search | +0.00 [+0.00, +0.00] | 69.96% | — | — |
| Always take shared PPO | +0.16 [-3.58, +3.71] | 69.79% | -0.17 [-4.88, +4.54] | — |
| Public-feature override | +0.31 [-0.69, +1.42] | 71.42% | +1.46 [-1.62, +4.54] | 72/251 |
| Transformer override | +0.02 [-0.80, +1.05] | 71.50% | +1.54 [-1.38, +4.54] | 86/249 |

Choosing the winning order on four continuations and testing it on four independent continuations changed the held-board score by +1.11 [-0.58, +3.20] points. This measures repeatable advantage on sampled disagreement states. The 128 full games weight fixtures by the locked league opponent mix and include games with no disagreement.

Selected for the 640-game league: jointterminaloverride.

Frozen league: 67.92%.

[Locked protocol](protocol.md) · [Every original roll-in roster and chosen four](boards.json) · [Independent branches](validation.json) · [Matched full games](selection.json) · [Team matrix](team-matrix.md) · [League status](verified.json)
