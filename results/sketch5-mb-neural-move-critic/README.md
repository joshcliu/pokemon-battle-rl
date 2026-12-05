# A neural critic to rank eight joint moves

The four frozen PPO checkpoints feed the same search and independent shortlist proposer. The direct critic and reward-trained policy shared the original 374 disagreements, 706 distinct eligible menus and 10,761 terminal action outcomes. The critic estimates win-equivalent return from taking one candidate and playing the archived continuation. The separate policy learns from roster-excluded critic predictions with a KL penalty toward the search prior.

| Player | W–D–L | Weighted score | Difference vs ordinary search [95%] | Difference vs linear chooser [95%] |
|---|---:|---:|---:|---:|
| Ordinary search | 172–0–84 | 66.67% | — | — |
| Independent linear chooser | 178–0–78 | 68.85% | +2.19 [-0.66, +5.23] | — |
| Neural critic ranks moves | 160–0–96 | 61.92% | -4.75 [-11.61, +2.19] | -6.94 [-13.10, -0.69] |
| Policy trained with critic rewards | 158–0–98 | 61.15% | -5.52 [-11.53, +0.65] | -7.71 [-13.80, -1.46] |

| Paired change | Points [95%] | Loss to win or improved | Win to loss or worsened |
|---|---:|---:|---:|
| Neural critic ranks moves vs Independent linear chooser | -6.94 [-13.10, -0.69] | 27 | 45 |
| Policy trained with critic rewards vs Independent linear chooser | -7.71 [-13.80, -1.46] | 23 | 43 |
| Policy trained with critic rewards vs Neural critic ranks moves | -0.77 [-6.50, +4.87] | 30 | 32 |
| Neural critic ranks moves vs Ordinary search | -4.75 [-11.61, +2.19] | 33 | 45 |
| Policy trained with critic rewards vs Ordinary search | -5.52 [-11.53, +0.65] | 25 | 39 |

| Opponent | Games | Weight | Ordinary | Linear | Neural critic | Critic-reward policy |
|---|---:|---:|---:|---:|---:|---:|
| champion-bc-reply | 80 | 32.50% | 58.75% | 58.75% | 58.75% | 55.00% |
| champion-heuristic | 80 | 32.50% | 60.00% | 60.00% | 48.75% | 51.25% |
| independent-ppo | 32 | 11.67% | 84.38% | 87.50% | 81.25% | 78.12% |
| released-bc | 32 | 11.67% | 87.50% | 93.75% | 84.38% | 84.38% |
| round2-reference | 32 | 11.67% | 68.75% | 78.12% | 65.62% | 65.62% |

## Architecture and decisions

Each ensemble member encodes 112 public board features into 16 units and 41 per-move features into 24. Its shared 32-unit scoring layer sees the move embedding, board embedding, and mean of the eight move embeddings. The 4,946-parameter critic uses the searched value gap as a residual prior, adds a board intercept and outputs a probability. The 4,929-parameter policy outputs a categorical distribution over the eight moves. Both use the point fit and 16 board bootstrap fits. A change must beat the incumbent by one point after subtracting one bootstrap standard deviation.

The critic's roster-excluded RMSE for within-menu action differences was 0.2345. A predictor giving all eight moves the same score had RMSE 0.2361. The target was the observed three-draw mean after centering each menu. The actor maximized exact expected critic advantage minus 0.05 times KL to a fixed search prior, using eight roster-excluded folds for its critic reward. Terminal outcomes supervised the critic. This was an offline policy update.

| Player | Changed final moves | Eligible decisions |
|---|---:|---:|
| Independent linear chooser | 127 | 1619 |
| Neural critic ranks moves | 1134 | 1784 |
| Policy trained with critic rewards | 1050 | 1665 |

The 256 games begin at native BC preview on 128 reciprocal roster pairs across model seeds 2–5. Both lineups, seats, opposing policies and battle seeds match the older development panel. Intervals resample matched pairs within opponent and panel. The linear control reproduced all 20 replay transcripts in the parity sample.

[Protocol](protocol.md) · [Exact team assignments and submitted fours](../sketch5-mb-first-disagreement/teams.md) · [All training positions and evaluation fixtures](../sketch5-mb-full-menu-374/inputs.json) · [Fold membership](training.json) · [Fitted networks](models.pt) · [Individual outcomes](evaluation.json)
