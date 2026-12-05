# How often do public move locks change the outcome?

The trained proposer and final search selector were identical across all players. Only the reconstruction of publicly identified move restrictions changed. Native BC submitted exactly the same four Pokémon in every matched game.

| Simulator state | Full-game weighted score | Difference vs original, points [paired 95%] |
|---|---:|---:|
| Original joint proposer | 66.63% | Reference |
| Restore Choice lock | 66.63% | +0.00 [-2.19, +2.19] |
| Restore Encore | 66.63% | +0.00 [+0.00, +0.00] |
| Restore both | 66.63% | +0.00 [-2.19, +2.19] |

| Inference on original player's states | Learner legal requests checked | Excluded a legal native move | Struggle | Opponent active-slot exposures |
|---|---:|---:|---:|---:|
| Choice | 54 | 0 | 0 | 80 |
| Encore | 11 | 0 | 0 | 3 |

The selection decision was no correction advanced.
The deterministic native probe reproduced the active move lists, Encore expiration and Choice reset on switching. The public-trajectory audit independently compared the inferred lock to the learner's actual legal request.

[All teams and native lineups](team-matrix.md) · [Native requests](native-requests.json) · [Legal-support audit](support.json) · [Study protocol](protocol.md)
