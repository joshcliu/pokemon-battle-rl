# When do joint proposal labels give the learner a real decision?

From each board we tried every two-of-four shortlist. The default pair contains the original proposer’s top two suggestions. For this diagnostic, both selectors can inspect three terminal draws, with ties resolved toward the first subset. We score the move search executes on the other three draws and average all 20 splits. This measures the supervision available to a learner. It does not measure the performance of a deployed policy.

| Split | Opponents | Boards with multiple possible moves / total | Choosing by average return of the two proposals | Choosing by return of executed move | Paired difference, points [95%] |
|---|---|---:|---:|---:|---:|
| Fitting | all | 35 / 128 | +0.38 [-0.54, +1.85] | +1.00 [-0.47, +3.07] | +0.62 [-0.18, +2.03] |
| Fitting | search champions | 27 / 83 | +0.70 [-0.71, +2.93] | +1.65 [-0.58, +4.84] | +0.95 [-0.28, +3.13] |
| Fitting | other three | 8 / 45 | -0.22 [-0.67, +0.00] | -0.22 [-0.67, +0.00] | +0.00 [+0.00, +0.00] |
| Held-out | all | 8 / 32 | +0.10 [-0.88, +1.63] | -0.33 [-0.98, +0.00] | -0.43 [-1.95, +0.88] |
| Held-out | search champions | 6 / 20 | +0.83 [+0.00, +2.50] | -0.50 [-1.50, +0.00] | -1.33 [-3.50, +0.00] |
| Held-out | other three | 2 / 12 | -1.25 [-3.75, +0.00] | +0.00 [+0.00, +0.00] | +1.25 [+0.00, +3.75] |

The public planner alone identifies a board where every shortlist selects the same move, before any expensive terminal rollout. Such a position supplies exactly zero return advantage for changing the shortlist. The reported whole-board estimates retain these positions. A follow-up can screen for variation on training rosters while preserving ordinary full games for evaluation.

[Exact moves and repeated-draw returns](returns.json) · [Learned PPO controls](README.md)
