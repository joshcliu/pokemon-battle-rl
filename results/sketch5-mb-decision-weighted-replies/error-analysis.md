# Which opposing orders are hard to forecast?

A sensitive turn is one where giving the planner the recorded opposing order changed its allied move. The 188 sensitive turns are drawn from the same 996 roster-disjoint validation decisions. The metric weights the five opponents as in the league and averages four checkpoints.

| Public predictor on sensitive turns | True pair supported | Exact top one | True pair in top three | True pair in top five | Exactly one command right | Neither right | Both move identities right, only targeting wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen six-order forecast | 100.00% | 7.61% | 41.02% | 57.98% | 64.02% | 28.36% | 11.71% |
| Decision-weighted forecast | 100.00% | 8.58% | 38.88% | 52.87% | 61.06% | 30.36% | 11.81% |

For a move, identity includes the move slot and Mega choice. For a switch it includes the Pokémon. Top-three and top-five count only legal commands with positive probability.

| Public signal on all held turns | Fraction flagged | Sensitive among flagged | Fraction of all sensitive turns found |
|---|---:|---:|---:|
| Small value margin between the best two allied commands | 26.11% | 32.83% | 45.04% |
| Low probability of the most likely opposing pair | 26.23% | 32.80% | 44.66% |

Each cutoff is the fitting-set lower quartile within opponent. These are descriptive stratified results. A deployed triage rule would need to use one public cutoff or infer the opponent type. [Full-game comparison](README.md)
