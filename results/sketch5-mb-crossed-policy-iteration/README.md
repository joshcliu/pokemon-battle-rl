# Does directly optimizing joint-action returns help?

Training a joint actor to maximize terminal returns changed the matched 128-game validation score from 61.19% to 62.17%. Its change was +0.98 points [paired 95% interval -4.62, +6.92]. The actor changed 122 of 549 eligible choices on its validation trajectories.

At 70 separately held-out four-action positions the policy changed 9 choices. Its measured change in branch win probability was -1.88 points [-4.53, -0.16]. Training reused all 174 fitting positions and their eight independently matched draws. The frozen contextual transformer, original shortlist and native BC previews were shared with the two value heads.

The loss computes how much terminal reward the actor would earn by assigning probability to each measured joint move, with a penalty for departing from the incumbent. This is one policy-improvement step using incumbent trajectories and continuations. During play the actor uses the highest-scoring legal pair.

The full-game validation gain did not reach the prespecified one-point threshold for league promotion.

[Protocol](protocol.md) · [Fitting and validation team matrix and submitted fours](../sketch5-mb-crossed-allies/collection.json) · [128 paired validation outcomes](selection.json) · [Branch diagnostics](branches.json) · [League result](verified.json)
