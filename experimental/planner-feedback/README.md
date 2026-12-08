# Preliminary planner-feedback run

This was an early local run of the 0.25-weight planner-feedback experiment. All three policies started from Carol Li’s round-2 checkpoints. On each matched game they faced the same released behavior-cloned opponent with the same teams, ordered lineups, simulator seed and seat. The standalone evaluation used greedy actions.

| Standalone policy | Local wins / 1,024 | Finished Sketch5 study |
| --- | ---: | ---: |
| Unchanged round 2 | 715 | 715 |
| Outcome-only PPO | 707 | 707 |
| PPO with planner feedback | 706 | 707 |

The run and the finished study use the same schedule. Three of the 3,072 policy-game records changed win/loss outcome between runs. The files below preserve the local observations. Use the [finished Sketch5 study](../../results/expert-feedback-ppo/README.md) for the reported estimates and uncertainty intervals.

| File | Contents |
| --- | --- |
| [Standalone games](standalone-games.csv.gz) | All 1,024 scheduled games per policy, across seeds 2–5 and both assignments of the 4 × 8 development team matrix. |
| [Partial search games](partial-search-games.csv.gz) | The 20 of 512 scheduled games per policy saved before search was interrupted. This subset cannot estimate performance over the full matrix. |
| [Fit diagnostics](fit.csv) | Training and probe counts, probe cross-entropy and agreement for each seed and policy. |

The [protocol](../../results/expert-feedback-ppo/protocol.md) specifies the schedule. The [historical training script](https://github.com/joshcliu/pokemon-battle-rl/blob/abca81d0c39d768d6747931212de62e8975072cb/scripts/mb_expert_feedback_ppo.py) and [original per-seed fit files](https://github.com/joshcliu/pokemon-battle-rl/tree/abca81d0c39d768d6747931212de62e8975072cb/results/expert-feedback-ppo) match this checkout byte for byte.
