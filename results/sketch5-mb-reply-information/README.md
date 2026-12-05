# Does knowing the opposing move change the result?

Across 128 full validation games, the contextual policy scored 53.40% with the opponent's committed simultaneous move withheld and 69.79% when its search could use that move. The paired change was +16.40 percentage points, with a 95% matchup-bootstrap interval from +8.27 to +24.83. The actual order could be used in 5,564 of 5,790 eligible hypothetical worlds (96.10%).

The controls reproduced the original moves at every logged decision, the native fours, outcome and turn count. The comparison uses 64 roster-disjoint prediction-validation matchups, with two simulator seeds per matchup. Scores use the frozen league opponent weights. The oracle has advance information unavailable to a playing policy. It is a diagnostic of this planner, outside the development leaderboard.

[Exact teams, changed choices and paired outcomes](verified.json) · [Protocol](protocol.md)
