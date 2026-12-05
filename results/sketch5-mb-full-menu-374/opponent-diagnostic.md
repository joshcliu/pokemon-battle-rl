# Where the wider chooser gained games

Independent training gained six net wins over ordinary search. Both search champions finished with exactly the same aggregate record against the independent heads as against ordinary search. This table also splits the training-only decision diagnostic by opponent to identify where additional simulations might help.

| Opponent | Training positions | Full-game results flipped, loss to win / win to loss | Two-rollout choice from both menus, gain [95%] | Independent head, gain [95%] |
|---|---:|---:|---:|---:|
| champion-bc-reply | 107 | 2 / 2 | +14.24 [+7.49, +21.29] | -3.49 [-7.64, +0.59] |
| champion-heuristic | 116 | 4 / 4 | +1.37 [-2.57, +5.58] | -0.58 [-3.41, +2.34] |
| independent-ppo | 57 | 1 / 0 | -2.12 [-6.84, +2.37] | -1.11 [-3.33, +0.00] |
| released-bc | 48 | 2 / 0 | +3.17 [-4.10, +10.95] | +1.24 [+0.00, +3.11] |
| round2-reference | 46 | 3 / 0 | +5.79 [-0.23, +12.55] | -3.54 [-8.32, +0.00] |

These exploratory intervals resample positions within checkpoint seed and weight the four seeds equally. There is one recorded disagreement per training-roster game. The rollout selector chooses using two native terminal outcomes per action and scores on the third. The trained head uses only public inputs with both rosters excluded from fitting. Each estimate measures one decision with the original continuation policy. The full-game flips come from evaluation rosters.

[Overall single-decision diagnostic](opportunity.md) · [All underlying single-decision measurements](opportunity.json) · [Full-game results](README.md)
