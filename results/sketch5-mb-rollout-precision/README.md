# A fixed budget for more training boards or more draws per move

The wide and high-precision players each used exactly 2,175 native terminal outcomes. The 64-board treatment reused 543 of those outcomes from the wide control and added 1,632. Each distinct move got twelve draws except on one three-command board, where a thirteenth draw used the remaining three games. The 64-board control used the same positions and only the first three draws. The two trainable heads sit above the same frozen PPO transformer.

| Player | First 128 | Second 128 | Pooled weighted score | Change vs original, points [paired 95%] |
|---|---:|---:|---:|---:|
| Original proposer and search | 64.35% | 69.31% | 66.83% | Reference |
| 256 boards, 3 draws | 62.00% | 66.79% | 64.40% | -2.44 [-5.60, +0.73] |
| 64 boards, 3 draws | 63.63% | 68.25% | 65.94% | -0.90 [-4.83, +3.04] |
| 64 boards, 12 draws, both heads | 63.54% | 66.62% | 65.08% | -1.75 [-5.41, +1.91] |
| 64 boards, 12 draws, proposer alone | 63.54% | 66.62% | 65.08% | -1.75 [-5.41, +1.91] |

| Controlled difference | Weighted points [paired 95%] |
|---|---:|
| Precision versus breadth at equal budget | +0.69 [-3.57, +4.75] |
| Extra draws on the same 64 boards | -0.85 [-3.98, +2.19] |
| Delegating the final choice to the unchanged search | +0.00 [+0.00, +0.00] |

Six independent draws per distinct move supplied 1,086 diagnostic terminal games. On the same fitting boards, selecting the best observed order from twelve draws versus three changed the held-draw gain by -1.24 [-2.27, -0.27] points. The corresponding change using the learned public policies was -0.22 [-0.97, +0.57] points. These are same-board repeatability estimates. Generalization is measured in the full games above.

The validation panels used 128 distinct unordered pairs from the 58 validation teams. 29 pairs were new across recorded study inputs. The other 99 were sampled with a new opponent/seed assignment. All cases used fresh battle seeds. The original 32 development and 16 final-reserve rosters were excluded. All five players used the same native BC preview, four checkpoint seeds, fixed opponents and eight-candidate, eight-world, three-turn search.

The locked selection decision was no candidate advanced.

[All fitting and evaluation teams, submitted fours and simulator seeds](teams.md) · [Study protocol](protocol.md) · [Matched effects](selection.json) · [Independent native endings](repeatability.json)
