# Does a denser reward help Carol’s round-2 PPO battle policy?

Completed checkpoints: 16,384, 65,536, 262,144 new on-policy decisions per arm per seed. The endpoints locked in advance are 16,384 and 262,144 decisions.

## Wins against released VGC-Bench BC

All entries use the same 2,048 fixtures at every budget. Both sides use native BC four-of-six preview. The actor selects its highest-probability legal joint command.

| New decisions | Terminal only | Shaping | Critic only | Shaping minus terminal, points | Critic only minus terminal, points |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 1415 (69.09%) | 1405 (68.60%) | 1419 (69.29%) | -0.49 [-3.12, +2.15] | +0.20 [-1.81, +2.15] |
| 65,536 | 1404 (68.56%) | 1421 (69.39%) | 1439 (70.26%) | +0.83 [-2.25, +4.10] | +1.71 [-1.76, +5.22] |
| 262,144 | 1393 (68.02%) | 1409 (68.80%) | 1441 (70.36%) | +0.78 [-2.39, +3.71] | +2.34 [-0.54, +5.22] |

The two primary shaping endpoints use paired 97.5% intervals. Other comparisons use nominal paired 95% intervals. All intervals resample the two roster pools and condition on the four training seeds. [Preregistered design](protocol.md)

## Mirrored head-to-head games

Each pair played 1,024 games per checkpoint. The two actors exchanged controllers on the same teams, four-Pokémon lineups, seats and simulator seed. Intervals use the paired matchup score, with draws counting one half.

| New decisions | First policy vs. second | Wins–losses–draws | Score, % [95% interval] |
| ---: | --- | ---: | ---: |
| 16,384 | Potential shaping vs. Terminal only | 513–511–0 | 50.10 [46.68, 53.61] |
| 16,384 | Potential in critic only vs. Terminal only | 498–526–0 | 48.63 [46.00, 51.66] |
| 16,384 | Potential in critic only vs. Potential shaping | 498–526–0 | 48.63 [45.02, 52.54] |
| 65,536 | Potential shaping vs. Terminal only | 512–512–0 | 50.00 [46.39, 53.42] |
| 65,536 | Potential in critic only vs. Terminal only | 515–509–0 | 50.29 [46.48, 54.00] |
| 65,536 | Potential in critic only vs. Potential shaping | 497–527–0 | 48.53 [44.14, 52.25] |
| 262,144 | Potential shaping vs. Terminal only | 489–535–0 | 47.75 [43.07, 52.05] |
| 262,144 | Potential in critic only vs. Terminal only | 506–518–0 | 49.41 [45.51, 53.91] |
| 262,144 | Potential in critic only vs. Potential shaping | 509–515–0 | 49.71 [46.39, 53.12] |

## Reward and calibration

The frozen potential predicts terminal score from the released BC critic’s public pre-action embedding. A logistic model trained on 1,024 archived training-pool battles, weighting each battle equally. The model sees only the acting player’s observation at that decision, including its own team and public opponent information. Its held-out check used 128 separate battles from the training roster pools.

Validation Brier score was 0.2290 versus 0.2367 for constant training prevalence. Mean predicted score was 66.40% versus 62.50% observed. [Calibration and reliability bins](calibration.json)

All arms inherit the actor and critic from Carol’s checkpoint. Shaped PPO adds γΦ(next) − Φ(now) in terminal-reward units, with zero potential at true terminals. Critic-only PPO uses terminal rewards and a trainable coefficient on that same Φ in its value head. The coefficient starts at zero. Its strength measures how much of the supplied feature the critic learned to use. All arms receive fresh on-policy action samples with matched training schedules and decision budgets. The first 512 states and actions match by hash within each seed. The shaping implementation checks the temporal-difference equivalence against a shifted baseline on every update.

| New decisions | Critic feature coefficient by seed (2 / 3 / 4 / 5) |
| ---: | --- |
| 16,384 | 0.0003 / 0.0011 / 0.0007 / 0.0010 |
| 65,536 | 0.0022 / 0.0022 / 0.0013 / 0.0014 |
| 262,144 | 0.0064 / 0.0071 / 0.0056 / 0.0017 |

Across the 128 validation battles, terminal-only rewards were nonzero on 128 of 1,441 decisions. Potential shaping added feedback on all 1,313 nonterminal decisions at a 10⁻⁶ tolerance. Its median absolute magnitude was 0.030 in terminal-reward units. The discounted shaping terms summed to the negative starting potential in every game (maximum error 2.2e-16). [Reward-density check](reward-audit.json)

## Exact team matrix

Training crosses the two training pools with reciprocal assignments against frozen BC. Each new test team in A plays each new team in B, and each policy pilots each roster. Selection excluded 164 earlier rosters and limited shared species to three. [Team sheets and hashes](rosters.json)

| Pool | Teams |
| --- | --- |
| Training A | MC461-MB, MB537, MB51, MB45, MB503, MB56, MB156, MB190, MB306, MB374, MB76, MB239, MB314, MB232, MB17, MB497, MB177, MB388, MB346, MB19, MB31, MB277, MB567, MB498, MB248, MB270, MB64, MB506 |
| Training B | MB501, MB245, MB269, MB387, MB106, MB90, MB40, MB102, MB319, MB365, MB13, MB434, MB429, MB551, MB205, MB539, MB300, MB165, MB466, MB342 |
| New test A | MB396, MB517, MB222, MB343, MB525, MB560, MB37, MB215 |
| New test B | MB495, MB192, MB271, MB510, MB305, MB332, MB134, MB219 |

## Data

- 16,384 decisions. [Paired intervals and four seed results](summary-16384.json) · [Game records](games-16384.csv.gz)
- 65,536 decisions. [Paired intervals and four seed results](summary-65536.json) · [Game records](games-65536.csv.gz)
- 262,144 decisions. [Paired intervals and four seed results](summary-262144.json) · [Game records](games-262144.csv.gz)

![Learning curves against released BC](learning-curve.png)
