# Can independent continuations reproduce a partner-dependent advantage?

On each board, use four matched draws per command to select the best move for each ally after averaging over the partner, or select the best of all four move pairs directly. Score both selections on the other four draws and then swap the halves. Ties favor the incumbent, followed by the archived command order. Differences in the table are terminal win-score points. Intervals resample whole fixtures separately within champion.

| Boards | Positions / fixtures | Additive choice vs incumbent | Joint choice vs incumbent | Joint minus additive, paired 95% interval | Strict reversals repeated / found |
|---|---:|---:|---:|---:|---:|
| Nested fitting boards | 128 / 128 | +6.64 | +7.32 | +0.68 [-1.07, +2.34] | 4 / 52 |
| Roster-disjoint boards | 64 / 40 | +4.84 | +4.84 | +0.00 [-2.03, +1.88] | 8 / 21 |

A strict reversal means that an ally preferred opposite moves under the two partner commands. Repetition requires both signs to recur on the independent half. Counts include both allies and both splits. These comparisons reuse the same board for selection and evaluation and measure signal available to training.

## Full games changed by the 512-board partner model

The broad partner model improved 4 game outcomes and worsened 8 versus the incumbent. The examples below use the first fixture in file order for each available direction of change. Later decisions and battle randomness can also contribute to the result.

- MB190 against MB343, independent-ppo, seed 3, game 1513300702. On turn 4, the incumbent chose `move extremespeed 1, move protect` and the challenger chose `move extremespeed 1, move wavecrash 2`. The terminal score went from 0 to 1.
- MB343 against MB190, independent-ppo, seed 3, game 1513300703. On turn 5, the incumbent chose `move tripleaxel 1, move hurricane 2` and the challenger chose `move tripleaxel 2, move hurricane 2`. The terminal score went from 1 to 0.

[All board-level estimates and changed games](credit-reliability.json) · [Full-game team matrix](team-matrix.md) · [Main result](README.md)
