# Joint PPO with matched terminal feedback

The auxiliary-loss challenger scored 58.7% with search. Adding paired outcomes changed the score by +0.23 percentage points versus the identical higher-rate PPO control (paired 95% interval -2.29 to +2.57). Against Carol’s round 2 the difference was -0.22 points (-3.57 to +2.85).

Both models train the final actor and critic transformer blocks, output layers, four expert outputs and rank-24 pair head together. The head’s learning rate increases tenfold in both arms. PPO receives the terminal win/draw/loss. The treatment additionally learns from two legal joint orders at the same board with one partner’s choice held fixed. A draw in which one order scores better supplies a pairwise logistic training target. The auxiliary gradient goes directly to the pair head. The subsequent plays use the frozen round-2 policy with matched RNG. [Locked protocol](protocol.md)

The credit-assignment design draws on the idea of varying one action while holding the partner fixed. Here the target is a difference in terminal results from paired simulations. [Foerster et al., Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926)

## Full games from preview

| Model | Actor only | Fixed three-turn search |
|---|---:|---:|
| Round 2 | 44.0% | 58.9% |
| Original pair PPO | 41.8% | 57.3% |
| Higher-rate PPO | 41.8% | 58.4% |
| Higher-rate PPO + paired outcomes | 40.3% | 58.7% |

Each cell covers 640 games on 16 roster pairs in both directions, five opponents and seeds 2–5. Scores use the frozen league weights and half credit for draws. The 95% intervals resample the 16 roster pairs 20,000 times and are conditional on these checkpoint seeds.

| Comparison | Deployment | Change (pp) | Paired 95% interval | By seed 2, 3, 4, 5 (pp) |
|---|---|---:|---:|---|
| Paired feedback vs higher-rate control | actor | -1.58 | -4.82 to +1.73 | +1.74, -4.66, -3.85, +0.44 |
| Higher rate vs original rate | actor | +0.02 | -3.63 to +3.21 | +0.65, +2.32, -2.97, +0.08 |
| Paired feedback vs round 2 | actor | -3.76 | -6.06 to -1.52 | -5.44, -5.31, -5.73, +1.46 |
| Paired feedback vs higher-rate control | heuristic | +0.23 | -2.29 to +2.57 | +2.84, +2.40, -0.81, -3.49 |
| Higher rate vs original rate | heuristic | +1.13 | -1.17 to +3.41 | -0.36, -5.89, +4.51, +6.25 |
| Paired feedback vs round 2 | heuristic | -0.22 | -3.57 to +2.85 | +2.92, +1.51, -3.20, -2.11 |

| Opponent with fixed search | Weight | Round 2 | Original pair PPO | Higher-rate PPO | With paired feedback |
|---|---:|---:|---:|---:|---:|
| released-bc | 11.7% | 88.3% | 85.9% | 86.7% | 81.2% |
| independent-ppo | 11.7% | 76.6% | 73.4% | 75.0% | 75.8% |
| round2-reference | 11.7% | 65.6% | 64.1% | 64.8% | 67.2% |
| champion-heuristic | 32.5% | 45.3% | 48.4% | 48.4% | 48.4% |
| champion-bc-reply | 32.5% | 53.1% | 47.7% | 50.0% | 51.6% |

## Did the head learn which command to change?

A strict winner has the higher average terminal result over four matched draws. Ordering accuracy measures which of the two tested commands the model prefers. Top-eight coverage measures whether search can consider that winner. Head-on/off counts compare each model with its own residual disabled.

| Fixture set | Model | Correct ordering / strict | Better alternative preferred / alternative wins | Winner in top 8 / strict | First pick changed / eligible | Shortlist changed / eligible | Median absolute change in logit margin |
|---|---|---:|---:|---:|---:|---:|---:|
| training | parent | 116/195 | 0/79 | 157/195 | 0/476 | 0/476 | 0.000 |
| training | old | 117/195 | 1/79 | 157/195 | 2/476 | 15/476 | 0.013 |
| training | rate | 117/195 | 1/79 | 159/195 | 21/476 | 71/476 | 0.101 |
| training | paired | 121/195 | 6/79 | 159/195 | 48/476 | 153/476 | 0.247 |
| fresh | parent | 28/50 | 0/22 | 38/50 | 0/119 | 0/119 | 0.000 |
| fresh | old | 28/50 | 0/22 | 39/50 | 1/119 | 1/119 | 0.012 |
| fresh | rate | 27/50 | 0/22 | 38/50 | 5/119 | 16/119 | 0.090 |
| fresh | paired | 26/50 | 0/22 | 37/50 | 9/119 | 34/119 | 0.191 |
| previous_probe | parent | 22/41 | 0/19 | 31/41 | 0/80 | 0/80 | 0.000 |
| previous_probe | old | 22/41 | 0/19 | 32/41 | 0/80 | 2/80 | 0.009 |
| previous_probe | rate | 23/41 | 1/19 | 32/41 | 3/80 | 6/80 | 0.129 |
| previous_probe | paired | 23/41 | 1/19 | 31/41 | 7/80 | 24/80 | 0.199 |

| PPO decisions | Model | Training pair order correct | Fresh pair order correct | Fresh first choices changed by the head |
|---:|---|---:|---:|---:|
| 2048 | rate | 117/195 | 28/50 | 2/119 |
| 2048 | paired | 116/195 | 28/50 | 5/119 |
| 8192 | rate | 118/195 | 27/50 | 5/119 |
| 8192 | paired | 119/195 | 27/50 | 7/119 |
| 16384 | rate | 117/195 | 27/50 | 5/119 |
| 16384 | paired | 121/195 | 26/50 | 9/119 |

| Positions where the alternative scored better | Residual moved toward the winner | Median preference for the original command before the residual (logits) | Median residual change in that preference |
|---|---:|---:|---:|
| training | 71/79 | 3.69 | -0.45 |
| fresh | 11/22 | 4.14 | -0.03 |
| previous_probe | 9/19 | 4.71 | +0.02 |

The training bank contained 476 eligible positions from 480 attempts and 3,808 terminal continuations. The fresh ranking diagnostic used 119 positions from 120 attempts and 952 continuations. The older 80-position development probe uses separate teams from the auxiliary bank. PPO used 16,384 on-policy decisions per arm and seed in addition to this branch budget. The terminal labels describe both first actions under the parent continuation policy in a shared hidden simulator world.

## Team matrix

Both teams use BC preview to select four Pokémon from six. Every screen row is played in both directions with all five opponents. The final 16-team reserve remains available. [Exact team matrix for PPO, paired branches and evaluation](team-matrices.json)

| Team A | Team B |
|---|---|
| MB449 | MB125 |
| MB124 | MB220 |
| MB228 | MB52 |
| MB194 | MB514 |
| MB541 | MB423 |
| MB183 | MB316 |
| MB432 | MB504 |
| MB385 | MB15 |
| MB23 | MB299 |
| MB2 | MB550 |
| MB264 | MB249 |
| MB369 | MB39 |
| MB289 | MB242 |
| MB464 | MB573 |
| MB204 | MB439 |
| MB458 | MB168 |

## Does the best move depend on the partner’s command?

Across 59 legal four-command comparisons, both conditional preferences had strict empirical winners in 15 positions. The winning focal move reversed when the partner changed commands in 4 of those positions. The four cells have four continuations each. The interaction sign compares the two conditional margins, including positions with a tied conditional preference. [Supplementary protocol](interaction-probe.md) · [All four-command outcomes](interactions.json)

| Model | Both preferences correct on strict cases | Both correct on reversals | Correct interaction sign on nonzero cases |
|---|---:|---:|---:|
| parent | 6/15 | 0/4 | 9/23 |
| old | 6/15 | 0/4 | 13/23 |
| rate | 6/15 | 0/4 | 12/23 |
| paired | 6/15 | 0/4 | 13/23 |

One observed reversal occurred on turn 1 with MB17 against MB269. Each row uses the same four continuation draws.

| Left command | Right command | Wins | Draws | Losses |
|---|---|---:|---:|---:|
| eruption | Switch 2 | 0 | 0 | 4 |
| eruption | protect | 4 | 0 | 0 |
| weatherball (+2) | Switch 2 | 3 | 0 | 1 |
| weatherball (+2) | protect | 1 | 0 | 3 |

## Interpretation

Keep Carol’s round-2 model as the incumbent. Increasing the pair head’s learning rate and adding terminal comparisons made it change first choices and search shortlists. Its adjustments toward winning alternatives transferred poorly to new positions, and its standalone score fell below the parent. The searched league difference between the two higher-rate arms is small relative to its paired interval.

A controlled follow-up would train the pair head on four legal orders from each training position. Estimate how much switching the focal move changes win probability under each of two partner moves, and learn the difference between those effects. Pairwise and four-way training should receive the same simulator budget, transformer, PPO settings, native preview and evaluation. Measure both preferences on fresh, independently repeated reversals and retain the full-game league score as the primary endpoint. The four observed reversals motivate this test, with substantial sampling uncertainty from four draws per cell.

[Score and confidence interval data](screen.json) · [Fresh diagnostic outcomes](diagnostic-fresh.json) · [Stage statuses and checkpoint hashes](verification.json)
