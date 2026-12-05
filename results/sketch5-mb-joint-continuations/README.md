# Learn the opposing pair in turns two and three of search

On held-out observed moves, the later-turn policy improved joint log loss from 3.992 to 2.939. Its most probable legal pair matched 21.64% of observed orders, compared with 13.73% for the heuristic. These predictions use only simulator mechanics available after a hypothetical turn.

The deployed reference uses the modal learned opponent reply at the root. In the following two simulated turns, each arm changes only the opponent policy or its sampling. Every policy retains eight candidate joint commands, eight worlds, and the same learned battle actor and leaf value.

| Later opposing move policy | Weighted validation score | Change from sampled heuristic, points [paired 95%] |
|---|---:|---:|
| Heuristic, sampled | 58.02% | Reference |
| Heuristic, modal | 55.42% | -2.60 [-8.86, +3.73] |
| Learned, sampled | 55.50% | -2.52 [-8.85, +3.73] |
| Learned, modal | 54.60% | -3.42 [-10.40, +3.56] |

The model-by-sampling interaction was +1.71 points [-7.79, +10.81]. Each cell used the same 128 full games on 64 roster-disjoint matchups.

No alternative met the threshold for a full league evaluation.

[Protocol](protocol.md) · [All validation pairings, seeds and fours](selection.json) · [Verified league result](verified.json) · [Exact 640-game league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json)
