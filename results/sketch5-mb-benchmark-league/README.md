# A 60% development benchmark for Pokémon doubles RL

The deployed round-2 actor with corrected heuristic search scored **58.9%** on 640 verification games, with a 95% roster-pair bootstrap interval of 53.4% to 64.3%. The standalone actor scored **44.0%** on the same fixtures. Calibration used 160 games across 16 different roster pairings and gave 60.4%. The mixture was frozen before verification.

## Frozen opponent pool

Every candidate plays the same number of games against each opponent. The leaderboard aggregates the opponent-specific win rates using the weights below. A draw scores half a point. The two champions retain their entire archived battle policy and search procedure. The candidate never controls their commands. Both sides use native BC preview.

| Opponent | Weight | Calibration incumbent W–D–L | Verification actor W–D–L | Verification incumbent W–D–L | Incumbent win rate |
|---|---:|---:|---:|---:|---:|
| Released BC | 11.67% | 26–0–6 | 90–0–38 | 113–0–15 | 88.3% |
| Independent shared PPO (262k, seed 2) | 11.67% | 24–0–8 | 75–0–53 | 98–0–30 | 76.6% |
| Round-2 greedy actor (seed 3) | 11.67% | 21–0–11 | 56–0–72 | 84–0–44 | 65.6% |
| Frozen heuristic-search champion (seed 2) | 32.50% | 18–0–14 | 49–0–79 | 58–0–70 | 45.3% |
| Frozen BC-reply-search champion (seed 2) | 32.50% | 16–0–16 | 45–0–83 | 68–0–60 | 53.1% |

The incumbent had 421 outright wins and 0 draws in 640 games (unweighted win rate 65.8%). The weighted score reflects the chosen difficulty. Its checkpoint-specific scores for seeds 2, 3, 4, 5 were 52.9%, 58.3%, 65.3%, 59.1%.

The screen pairs each of 16 A rosters with the next B roster in the pool, wrapping at the end. Both directions play against all five opponents. Verification uses new pairings and battle seeds on familiar development rosters. The interval resamples the 16 roster pairs and is conditional on the four checkpoint seeds. The separate 16-team final reserve was unplayed.

## First RL challenger

Three on-policy PPO updates fine-tuned the output heads of the seed-2 actor on 120 training games (1,103 decisions). The training fixtures used 48 team IDs disjoint from all development and final-reserve IDs. Eight games per opponent per batch gave all five opponents coverage, with losses weighted to the frozen league mixture. The signal was terminal win/draw/loss. This pilot uses one training seed.

| Seed-2 deployment | Parent score | PPO score | Paired difference | 95% interval for difference |
|---|---:|---:|---:|---:|
| Actor only | 43.0% | 43.0% | +0.0 pp | -2.0 to +2.0 pp |
| Fixed heuristic search | 52.9% | 53.5% | +0.7 pp | -2.8 to +4.1 pp |

The update left the actor-only score unchanged. With fixed search it gained 0.65 percentage points, with a paired 95% interval from −2.76 to +4.06. The round-2 actor is still the incumbent.

The parent and challenger shared the full fixture list, preview choices, game seeds, and inference budget for each comparison. The pilot keeps the last of the three updates. Individual opponent improvements and regressions are in the paired result files.

## Exact team matrix

In each row play A against the listed B and B against A. Calibration used seed 2, and verification used seeds 2–5. The one-seed PPO test repeated the verification games for seed 2.

| A roster | Calibration B | Verification B |
|---|---|---|
| MB449 | MB168 | MB125 |
| MB124 | MB125 | MB220 |
| MB228 | MB220 | MB52 |
| MB194 | MB52 | MB514 |
| MB541 | MB514 | MB423 |
| MB183 | MB423 | MB316 |
| MB432 | MB316 | MB504 |
| MB385 | MB504 | MB15 |
| MB23 | MB15 | MB299 |
| MB2 | MB299 | MB550 |
| MB264 | MB550 | MB249 |
| MB369 | MB249 | MB39 |
| MB289 | MB39 | MB242 |
| MB464 | MB242 | MB573 |
| MB204 | MB573 | MB439 |
| MB458 | MB439 | MB168 |

## Reproducibility

All 96 archived calibration games against the three v1 opponents reproduced their outcomes and turn counts. Both searched opponents matched their archived commands from both seats in the opening-position audit. All full-game results, weight locks and paired comparisons were verified on Sketch5.

[Run a PPO candidate against the league](usage.md) · [Precommitted protocol](protocol.md) · [Opponent weights](weights.json) · [Per-game results](scores/) · [Paired comparisons](comparisons/) · [Training roster matrix and hyperparameters](ppo-pilot/training-protocol.json)
