# PPO for the transformer that proposes a joint move

The auxiliary arm trained on 128 complete on-policy preview games and 1,216 matched terminal continuations per seed. The equal-outcome-budget control used 1,344 complete PPO games. The short PPO control used the same 128 online fixtures as the auxiliary arm. Every seed updated its final transformer block, contextual joint-command head and value baseline. The frozen opponent predictor, native preview, eight-by-eight three-turn search and leaf evaluator were shared across the three arms.

| Challenger | Proposal only, 128 games | With search, 128 games | Searched change vs incumbent, points [paired 95%] |
|---|---:|---:|---:|
| Incumbent | 36.19% | 61.19% | Reference |
| Equal-budget terminal PPO | 36.10% | 61.19% | +0.00 [+0.00, +0.00] |
| PPO with matched joint-command advantages | 34.56% | 61.19% | +0.00 [+0.00, +0.00] |
| Short terminal PPO | 36.10% | 61.19% | +0.00 [+0.00, +0.00] |

At the matched terminal-outcome budget, auxiliary joint-command training changed searched strength by +0.00 points [+0.00, +0.00]. Counterfactual continuations began from visited positions and used incumbent play after the measured command. Ordinary PPO played and sampled actions from preview. Total decision counts differ.

No challenger gained the one weighted point needed for promotion to the frozen league.

[Protocol](protocol.md) · [All training teams, opponents, starting seats, seeds and branch draw assignments](inputs.json) · [Training games and submitted fours](updates/) · [All validation pairings, lineups and scores](selection.json) · [Frozen league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Budget checks](audit.json) · [League verification](verified.json)
