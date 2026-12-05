# What do the two replacement shortlist slots buy?

On the same held-out boards, allow the incumbent’s chosen move and two alternatives. Pick one using three matched draws and score its advantage on the other three. Ties favor the incumbent. Average all twenty splits, then resample whole matchups within each opponent. Each pool gets the same number of shortlist slots. The original tail can include the move the incumbent already chose.

| Pair offered alongside the incumbent’s choice | Gain on independent terminal draws, points [95%] |
|---|---:|
| Original two tail slots | +7.79 [+1.05, +16.11] |
| Original PPO’s two outside proposals | +5.87 [-0.97, +14.17] |
| Updated PPO’s two outside proposals | +5.87 [-0.97, +14.17] |
| Updated outside proposals minus the two original slots | -1.93 [-6.73, +2.61] |

The following examples use the first three draws to select a proposal and the last three to check it. They illustrate sampling variation on one turn; full games are scored separately.

- MB421 vs MB562, champion-bc-reply, seed 5, turn 2. Replacing `move zapcannon 1, move powergem 1` with `move protect, switch Sylveon` changed mean score by +100.0 points on the first three draws and +66.7 on the next three.
- MB36 vs MB226, champion-heuristic, seed 2, turn 5. Replacing `move earthpower 2, move flareblitz 2` with `move dracometeor 2, move throatchop 2` changed mean score by +33.3 points on the first three draws and +0.0 on the next three.

[All measured commands and exact training rosters](boards.json) · [Full-game results](README.md)
