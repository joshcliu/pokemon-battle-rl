# Training the proposer on the move that search plays

Six possible two-move shortlists were reconstructed with the deployment search on each of 160 boards. The first proposal pair reproduced the deployed move on every board. Each action with an existing matched outcome reused it. The missing protected actions and exact repeated-action checks required 828 additional terminal games.

| Board split | At least two different moves could be played | Gain with draw-based subset selection | Mean-return PPO vs initial | Executed-return PPO vs initial | Executed-return minus mean-return PPO |
|---|---:|---:|---:|---:|---:|
| 128 fitting boards | 35 / 128 | +1.00 [-0.46, +3.07] | +0.40 [+0.00, +1.19] | +1.19 [+0.00, +3.17] | +0.79 [+0.00, +2.38] |
| 32 held-out boards | 8 / 32 | -0.33 [-0.98, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

Changes are percentage points with matched 95% intervals over board matchups. The draw-based selector uses three draws for selection and the other three for scoring. Both learned policies use four fitting draws. Their fitting diagnostics use the two untouched draws and their validation diagnostics use all six draws from separate rosters.

The learner chooses two legal joint orders for the planner. Its counterfactual training return is the outcome of the order search would actually execute. A protected command can win for all six proposal pairs, in which case the proposer cannot change the outcome at this board.

The learned policy missed the prespecified branch threshold for playing a new 128-game panel. The verified league high remains the independently measured score of the original proposer on the development league.

[Locked protocol](protocol.md) · [Exact training teams and commands](../sketch5-mb-ppo-alternative-moves/boards.json) · [All search winners](traces.json) · [All matched outcomes](returns.json) · [Branch decision](branches.json) · [Credit assignment by opponent](credit.md) · [Exact fixture schedule](inputs.json) · [Original selection and league results](../sketch5-mb-ppo-alternative-moves/league-comparison.md)
