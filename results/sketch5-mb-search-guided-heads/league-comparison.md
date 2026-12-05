# Frozen league verification

The jointly trained proposer can supply two moves, each controlling both allied Pokémon. The PPO/search selector makes the final choice. Scores weight the heuristic and BC-reply champions at 32.5% each, with the other three opponents splitting the remaining 35%. Every result was recomputed from a native battle transcript record, matched by model seed, seat, team direction, simulator seed and both opening fours.

## Frozen development

The candidate scored **70.59%** over 640 games. The matched reference mb70-nativefallencounter-heuristic scored 69.60%. The paired difference was +0.98 points [-1.54, +3.50].

| Opponent | Candidate W–D–L | Reference W–D–L |
|---|---:|---:|
| champion-bc-reply | 83–0–45 | 80–0–48 |
| champion-heuristic | 83–0–45 | 85–0–43 |
| independent-ppo | 104–0–24 | 100–0–28 |
| released-bc | 109–0–19 | 107–0–21 |
| round2-reference | 99–0–29 | 97–0–31 |

## Independent confirmation

The candidate scored **66.03%** over 1280 games. The matched reference round2-heuristic scored 59.52%. The paired difference was +6.51 points [+1.45, +11.80].

| Opponent | Candidate W–D–L | Reference W–D–L |
|---|---:|---:|
| champion-bc-reply | 151–0–105 | 129–0–127 |
| champion-heuristic | 148–0–108 | 132–0–124 |
| independent-ppo | 204–0–52 | 203–0–53 |
| released-bc | 222–0–34 | 206–0–50 |
| round2-reference | 190–0–66 | 170–0–86 |

## Which matchups changed the aggregate?

Each row compares the same frozen player on different roster pairings. Its contribution is the change in that opponent's win rate multiplied by the original league weight.

| Opponent | Frozen 640 | Independent 1,280 | Contribution to score change, points |
|---|---:|---:|---:|
| champion-bc-reply | 64.84% | 58.98% | -1.90 |
| champion-heuristic | 64.84% | 57.81% | -2.29 |
| independent-ppo | 81.25% | 79.69% | -0.18 |
| released-bc | 85.16% | 86.72% | +0.18 |
| round2-reference | 77.34% | 74.22% | -0.36 |

With the same round-2 search reference on both panels, round 2 scored 58.88% on development and 59.52% on confirmation. The challenger's advantage over round 2 was +11.71 and +6.51 points respectively.

[Exact 640-game team and lineup matrix](../sketch5-mb-fallen-allies/frozen-team-matrix.md) · [Study and selection controls](README.md)
[Exact 1,280-game confirmation matchups](confirmation-team-matrix.md)
