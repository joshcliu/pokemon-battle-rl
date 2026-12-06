# Target search at two disputed replacements

All players used the registered 512 native-preview fixtures on 58 validation rosters, four frozen PPO checkpoints and five league opponents. The paired intervals resample reciprocal team pairs within opponent and panel. The linear chooser and neural critic first rank the menu after a four-world pilot. At a disagreement the targeted player gives the two nominated moves 16 additional public worlds each, retaining the pilot observations. The uniform control gives every move four additional worlds and chooses between the same two nominees. Search uses three-turn forecasts throughout.

## Exact whole-game simulation budgets

Within each paired game both policies received exactly the same number of requested candidate-world simulations and started and completed the same number of native paths. Each policy used its own search-free fallback after the last funded decision. The cutoff was determined from simulation counts alone.

| Comparison | Player | W–D–L | Weighted score | Requested slots | Native paths started | Paths completed | Games with curtailed search |
|---|---|---:|---:|---:|---:|---:|---:|
| vs Ordinary search | Ordinary search | 342–0–170 | 66.30% | 231,200 | 230,992 | 230,880 | 80 |
| vs Ordinary search | Disagreement-targeted search | 336–0–176 | 65.13% | 231,200 | 230,992 | 230,880 | 76 |
| vs Uniform allocation control | Uniform allocation control | 339–0–173 | 65.76% | 240,712 | 240,504 | 240,392 | 5 |
| vs Uniform allocation control | Disagreement-targeted search | 338–0–174 | 65.55% | 240,712 | 240,504 | 240,392 | 7 |

| Targeted minus reference | Points [paired 95%] | Improved games | Worsened games |
|---|---:|---:|---:|
| Ordinary search | -1.18 [-3.33, +0.97] | 13 | 19 |
| Uniform allocation control | -0.20 [-0.61, +0.00] | 0 | 1 |

## Normal play with 64 slots per full-menu decision

This comparison funds search through the end of every battle. Different game lengths can use different totals. Ordinary search reproduced all 512 archived action transcripts, lineups and outcomes.

| Player | W–D–L | Weighted score | Requested | Started | Completed | Disagreements | Neural move won the second search |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary search | 343–0–169 | 66.51% | 243,832 | 243,624 | 243,512 | 0 | 0 |
| Uniform allocation control | 339–0–173 | 65.76% | 241,096 | 240,888 | 240,776 | 139 | 44 |
| Disagreement-targeted search | 338–0–174 | 65.55% | 241,480 | 241,272 | 241,160 | 139 | 43 |

Targeted search versus ordinary search changed the natural-play score by -0.95 [-3.08, +1.18] points.

Targeted search versus uniform allocation control changed the natural-play score by -0.20 [-0.61, +0.00] points.

## Opponents in the exact match against ordinary search

| Opponent | Games per policy | League weight | Ordinary | Targeted |
|---|---:|---:|---:|---:|
| champion-bc-reply | 160 | 32.50% | 58.75% | 58.13% |
| champion-heuristic | 160 | 32.50% | 60.00% | 58.13% |
| independent-ppo | 64 | 11.67% | 78.12% | 79.69% |
| released-bc | 64 | 11.67% | 87.50% | 82.81% |
| round2-reference | 64 | 11.67% | 71.88% | 71.88% |

Each extra world samples opponent reserves, public stat beliefs and battle randomness from the player's public position. Both disputed orders share those draws. A pilot world repeated to supply the frozen chooser's fixed-size summary is charged once and pooled once. Validity checks and early termination can cause differences between completed and requested work. The budget unit is a three-turn candidate/world trajectory. Inference overhead and wall-clock time are separate.

[Locked protocol](protocol.md) · [Exact teams, submitted fours, seats and battle seeds](../sketch5-mb-critic-trust-replication/teams.md) · [Fixture outcomes and confidence intervals](results.json) · [Per-game budget caps](caps.json) · [Budget pooled across games](suite.md) · [Independent terminal labels](terminal-diagnostic.md)
