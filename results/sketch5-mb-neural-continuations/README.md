# Do learned follow-up moves improve three-turn Pokémon search?

We played 64 matched full battles per arm against released stochastic VGC-Bench BC on Sketch5. The round-2 battle actor and both native BC preview pickers were frozen. The primary comparison changes who plays turns two and three inside search.

| Planner | W–D–L | Win rate | Median searched decision | 90th percentile | Median opening decision |
|---|---:|---:|---:|---:|---:|
| Original planner | 54–0–10 | 84.4% | 0.74 s | 1.15 s | 1.72 s |
| Heuristic, frozen snapshots | 51–0–13 | 79.7% | 0.73 s | 1.13 s | 1.26 s |
| Neural, frozen snapshots | 49–0–15 | 76.6% | 4.19 s | 5.60 s | 5.67 s |

Learned continuations changed full-game score by **-3.1 percentage points** against the corrected heuristic (paired 95% interval -14.1 to +7.8). Both planners won 44 fixtures. Only the neural planner won 5, only the heuristic won 7, and neither won 8. The opening command agreed in 47/64 games.

Freezing stat-boost snapshots changed the heuristic’s score by -4.7 points versus the shipped planner. The original implementation could update earlier leaves when a later simulated turn changed a Pokémon’s boosts.

Timing includes observation encoding, inference, transport and simulation on a shared host. The searched-decision columns exclude opening and fallback decisions. Opening latency uses matched starting positions and includes first-use costs.

## Decision

The neural continuation planner took about 5.7 times as long per searched decision and won two fewer games than the corrected heuristic. This pilot gives us no empirical reason to distill its choices or spend another PPO run on them. The 95% interval still permits a modest improvement or a substantial loss. The shipped planner cleared 80% on this pilot; none of the three reached 90%.

Both follow-up policies changed together. To identify which one affected the rankings, a follow-up on development positions could change only our simulated actor or only the simulated opponent, with the corrected heuristic as the common baseline. The twelve full-game win reversals provide cases to inspect before locking a new held-out comparison.

## Team matrix and checkpoint seeds

Each listed pair played both team directions for all four checkpoint seeds, yielding eight battles per arm. The other 56 cross-pairings were outside this pilot.

| Roster A | Roster B | Original wins | Heuristic wins | Neural wins |
|---|---|---:|---:|---:|
| MB23 | MB15 | 7/8 | 6/8 | 6/8 |
| MB2 | MB299 | 6/8 | 6/8 | 5/8 |
| MB264 | MB550 | 7/8 | 7/8 | 5/8 |
| MB369 | MB249 | 6/8 | 6/8 | 6/8 |
| MB289 | MB39 | 5/8 | 4/8 | 5/8 |
| MB464 | MB242 | 7/8 | 6/8 | 8/8 |
| MB204 | MB573 | 8/8 | 8/8 | 8/8 |
| MB458 | MB439 | 8/8 | 8/8 | 6/8 |

| Checkpoint seed | Original wins | Heuristic wins | Neural wins |
|---:|---:|---:|---:|
| 2 | 13/16 | 12/16 | 13/16 |
| 3 | 14/16 | 14/16 | 13/16 |
| 4 | 14/16 | 13/16 | 13/16 |
| 5 | 13/16 | 12/16 | 10/16 |

## Verification

All 64 fixtures matched on simulator seed, seat, and both lineups. All opening root inputs matched. The two corrected arms also matched on immediate opening leaves. The development audit independently checked 17 searched roots against the original depth-one engine. Across held-out simulated continuations, Carol’s round-2 actor selected 60,434 commands and released BC selected 59,245. Each chose from its own view before either command was applied.

The paired 95% interval resamples eight roster pairs 20,000 times, retaining both directions and all four checkpoint seeds. One win counts as one point and a draw as half. The estimate is conditional on these checkpoints and the released BC opponent. All checkpoints were frozen.

[Locked protocol](protocol.md) · [Roster manifest](rosters.json) · [Per-game data and timings](games.jsonl) · [Analysis output](summary.json) · [Code and checkpoint hashes](protocol.sha256)
