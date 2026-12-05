# Counterfactual training for our own two allied moves

The two actors start with the same contextual battle transformer and learned opponent-response search. They reuse the actual games where changing the response model changed our joint move. Each alternative was assigned six matched terminal continuations. Both actors optimize the expected measured win under their own distribution over those alternatives, with a KL penalty toward the incumbent.

Training had 121 distinct boards. In 18 of them all four crossed orders were measured and present in the eight-command search shortlist. Validation had 33 boards from 23 matchups, including 3 complete four-order comparisons. On other training boards the interaction receives no gradient.

| Actor update | Change in held-out branch win score, points [paired 95%] |
|---|---:|
| Shared per-ally values | -2.96 [-7.55, +1.11] |
| Shared values plus trained partner interaction | -2.96 [-7.55, +1.11] |
| Interaction minus per-ally values | +0.00 [+0.00, +0.00] |

Validation constrains each decision to alternatives with measured terminal outcomes. The incumbent uses the learned-reply planner. These estimates apply to disagreements and depend on the original contextual policy for the remainder of each branch.

Neither policy met the prespecified two-point gain and positive lower confidence bound for full-game evaluation.

[Fixed policy-gradient procedure](protocol.md) · [Held-out choices, matchup clusters and intervals](validation.json) · [Full-game results for qualifying arms](verified.json) · [Exact team matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json)
