# Shared budget across 512 complete games

A round-robin scheduler funded 239,448 candidate-world slots for each player. It offered each active game one decision per round. Funding ended at the last common slot total both players reached. Only costs entered this calculation.

| Player | W–D–L | Weighted score | Requested | Started | Completed | Games cut short of their natural search allocation |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary search | 343–0–169 | 66.51% | 239,448 | 239,240 | 239,128 | 17 |
| Targeted search | 339–0–173 | 65.73% | 239,448 | 239,240 | 239,128 | 6 |

Targeted minus ordinary search was -0.77 [-2.92, +1.38] percentage points (paired 95% interval). It improved 14 and worsened 18 games.

[Exact per-game budgets and untruncated games](README.md) · [Scheduler](suite-protocol.md) · [Game allocations](suite-caps.json) · [Paired outcomes](suite.json)
