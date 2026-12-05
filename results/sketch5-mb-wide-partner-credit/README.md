# Does covering more battles teach better partner-dependent moves?

The incumbent played 640 fresh opening fixtures to obtain one distinct eligible board from each of 512 battles, 256 per champion. The two training budgets each used 4,096 terminal outcomes. Broad training used two matched draws for each of four legal commands on 512 boards. Deep training used eight draws per command on a nested set of 128 boards. Reusing common draws required 7,168 actual completed continuations. In 815 of 1,792 matched draws, at least one command produced a different final score.

| Challenger | Weighted win rate, 128 full games | Change vs incumbent, points [paired 95%] | Greedy branch gain, 64 boards | Changed / eligible search decisions |
|---|---:|---:|---:|---:|
| Incumbent | 60.29% | Reference | Reference | Reference |
| 128 boards, additive | 54.94% | -5.35 [-13.96, +3.42] | -2.34 pp | 247 / 593 |
| 128 boards, partner interaction | 55.02% | -5.27 [-14.60, +4.15] | -2.19 pp | 308 / 592 |
| 512 boards, additive | 54.04% | -6.25 [-11.94, -0.73] | -0.62 pp | 97 / 624 |
| 512 boards, partner interaction | 56.96% | -3.33 [-8.85, +1.46] | +0.47 pp | 113 / 634 |

Broader coverage for the joint head changed the paired weighted score by +1.94 points [-7.17, +11.27].

Adding the partner interaction at broad coverage changed the paired weighted score by +2.92 points [-2.69, +8.35].

No challenger reached the one-point promotion threshold.

All policies used the same native BC fours, simulator seeds, seats, opponents and eight-candidate, eight-world, three-turn budget. Full-game intervals resample complete reciprocal pairs within opponent. The 16 reserve rosters were excluded throughout.

[Protocol](protocol.md) · [Training boards, fours and exact crossed commands](boards.json) · [Every matched terminal outcome](outcomes.json) · [Fresh full-game matrix](team-matrix.md) · [Paired scores and decided moves](selection.json) · [Frozen league verification](verified.json)
