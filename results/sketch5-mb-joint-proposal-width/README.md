# Giving joint PPO more of the search budget

The same corrected simulator, preview, frozen final selector and eight-candidate search played 128 complete games per arm. Each outside candidate is a full doubles command with both allied moves or switches.

| Allocation | Weighted full-game score | Change vs original, points [paired 95%] | New moves executed / wider requests |
|---|---:|---:|---:|
| Two PPO slots, original | 68.90% | Reference | Reference |
| Four PPO slots, fixed ranking | 65.98% | -2.92 [-10.88, +5.04] | 141 / 838 |
| Six PPO slots, fixed ranking | 63.88% | -5.02 [-13.06, +2.85] | 309 / 889 |
| Four PPO slots, learned ranking | 62.73% | -6.17 [-14.46, +1.88] | 161 / 839 |

At identical four-slot width the learned ranking changed score by -3.25 [-10.56, +3.98] points versus the fixed ranking.

Promoted to the frozen league: none.

[Exact teams and native fours](team-matrix.md) · [Locked protocol](protocol.md) · [All paired comparisons](selection.json)
