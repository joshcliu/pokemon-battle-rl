# Did the first update choose better moves on the next cohort?

The 432 boards came from new fitting matchups reached by the first counterfactual PPO update. We used the native outcomes of three matched continuations per distinct physical move. All evaluated first-update checkpoints predate those games. Update two was allowed to train on the same labels afterward. This diagnostic isolates single-turn credit on visited changeable positions.

| Decision rule | Gain over the original anchor shortlist, weighted points [95%] |
|---|---:|
| Greedy on-policy PPO | +0.09 [-0.70, +0.87] |
| Greedy on-policy PPO plus matched outcomes | +0.31 [-0.41, +1.07] |
| Select on two draws, score on the remaining draw | +2.41 [+0.52, +4.43] |

The paired change for matched-outcome PPO versus terminal-only PPO was +0.22 [-0.07, +0.58] points. The logged greedy choices physically changed the deployed order on 40 and 35 boards respectively.

[Individual physical choices and roster pairs](prospective-turns.json) · [Full games](README.md)
