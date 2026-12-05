# Joint training for the proposer and final move selector

The first jointly trained pair scored 63.54% on 128 full games, versus 63.54% for separate training and 64.27% for the unchanged player. Only 25 of 256 training positions gave the conditional selector a nonzero three-draw terminal contrast. [Original factorial](../sketch5-mb-coupled-executed-moves/README.md) · [Decision-level diagnostic](../sketch5-mb-coupled-executed-moves/authority.md)

On the same 64 fitting games, choosing turns where the two decisions could interact found a position in 58 games. The final selector received different terminal return estimates in **16 games**, compared with **4** under the proposer-only sampling rule. Selecting the final move from two native endings and scoring on the third changed the opportunity estimate by -0.76 points [-1.54, -0.12]. [Pilot and all 64 team pairings](../sketch5-mb-joint-decision-sampling/README.md)

## Full-game test

Each policy used one training board from each of the same 256 games and three matched native endings per distinct move. We used 93 previously unused roster pairings as the selection pool and locked 64 of them in both directions before the pilot finished.

| Policy | Weighted full-game score |
|---|---:|
| Original proposer and search | 70.52% |
| Previous jointly trained heads | 72.23% |
| New turns, separate training | 69.71% |
| New turns, joint proposer alone | 68.17% |
| New turns, both jointly trained heads | 68.98% |

| Effect on the new 128 games | Paired difference [95%] |
|---|---:|
| Changing the sampler for the jointly trained pair | -3.25 points [-9.67, +3.00] |
| Joint versus separate fitting on the new boards | -0.73 points [-2.19, +0.00] |
| Adding the trained final chooser | +0.81 points [+0.00, +2.44] |

The locked full-game decision was **no promotion**. [Exact teams and submitted lineups](../sketch5-mb-interaction-prioritized-heads/team-matrix.md) · [All paired games and training choices](../sketch5-mb-interaction-prioritized-heads/README.md)

The established reference scored 70.59% on the 640-game development league and 66.03% on the 1,280 shifted games. The frozen benchmark uses model seeds 2–5, five weighted opponents, the native BC team-preview policy and the same eight-candidate, eight-world, three-turn search throughout. [All on-policy and transformer comparisons](onpolicy-search-credit.md)

On the 1,280 shifted fixtures, the archived separate proposer scored 66.20% and the archived joint proposer 66.03%. With the same final search selector the joint-training effect was -0.17 points [-4.25, +3.65]. This is a secondary control scheduled after both development scores were known. [Full matchup comparison](../sketch5-mb-search-guided-heads/shifted-proposer-control.md)
