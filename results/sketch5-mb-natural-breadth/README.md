# Board coverage versus repeat simulations for learning joint moves

Each arm used 1,216 natural terminal outcomes per checkpoint seed and trained the same critic. The wide schedule used 152 positions and two continuations per command. The deep schedule used a nested 38 positions and eight continuations per command. Each position had four joint allied commands. The forecast, frozen transformer and search budget were identical.

| Training | Weighted score on 128 full games | Change from incumbent, points [paired 95%] |
|---|---:|---:|
| Incumbent | 61.19% | Reference |
| Wider board coverage, two draws | 61.92% | +0.73 [-4.71, +6.33] |
| Repeated returns, eight draws | 58.19% | -3.00 [-8.77, +3.33] |

Wider coverage minus repeated draws changed full-game score by +3.73 points [-3.33, +10.63]. On the 64 unseen positions, its paired terminal effect was +1.56 points [+0.16, +3.28].

Neither arm gained the point required for promotion to the frozen league.

[Protocol](protocol.md) · [Every selected position and draw by seed](inputs.json) · [Training rosters, fours and moves](../sketch5-mb-joint-payoff/matrix.json) · [Full-game assignments, fours and results](selection.json) · [Frozen league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [League verification](verified.json)
