# Which battle orders actually changed?

Independent and fully coupled training produced different transcripts on 116 of 256 matched full games. Coupling improved 14 results and worsened 11. The remaining matches finished with the same score.

The examples use the first fixture in each direction. Both complete trajectories reproduced their original hashes. The middle score switches the first differing joint order, then gives control back to the independent policy for the rest of that seed.

| Our team / their team | Opponent | Turn | Our active pair | Their active pair | Independent order | Coupled order | Independent / first order changed / coupled |
|---|---|---:|---|---|---|---|---|
| MB323 / MB73 | round2-reference | 2 | Pelipper, Archaludon | Archaludon, Pelipper | move weatherball 1, move dragonpulse 1 | move hurricane 1, move dragonpulse 1 | 0 / 1 / 1 |
| MB362 / MB560 | champion-heuristic | 5 | Sneasler, Incineroar | Sneasler, Starmie | move direclaw 2, move fakeout 1 | move direclaw 2, move fakeout 2 | 1 / 0 / 0 |

[Native submitted fours, observations and full-game replay hashes](first-changes.json) · [Paired experiment](README.md)
