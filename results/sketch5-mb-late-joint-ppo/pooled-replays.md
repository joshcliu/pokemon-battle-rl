# First changed order on two independent full-game panels

This descriptive analysis followed the primary evaluations. Both panels deployed the same frozen ordinary search and physical-order PPO policies. The 256 reciprocal matchup pairs across panels are distinct. On every different full-game transcript both complete original games reproduced their recorded hashes. The single-order replay changes the first physical decision that differs, then returns to ordinary search.

| Panel | Games | Ordinary search | First change only | Joint PPO throughout | First vs ordinary, points [95%] | PPO vs ordinary, points [95%] | First vs full PPO, points [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Physical-order study | 256 | 71.78% | 67.35% | 67.40% | -4.43 [-7.92, -1.09] | -4.39 [-7.64, -1.22] | -0.04 [-1.22, +1.05] |
| Phase replication | 256 | 67.03% | 68.57% | 67.40% | +1.54 [-1.63, +4.79] | +0.36 [-2.84, +3.66] | +1.18 [+0.00, +2.68] |
| Pooled | 512 | 69.41% | 67.96% | 67.40% | -1.44 [-3.78, +0.91] | -2.01 [-4.34, +0.32] | +0.57 [-0.22, +1.38] |

| Panel | Changed transcripts | First change by turn two | Early first change improved / worsened |
|---|---:|---:|---:|
| Physical-order study | 91 | 50 | 3 / 12 |
| Phase replication | 91 | 56 | 11 / 5 |

The pooled estimate weights both panels equally and resamples reciprocal pairs within each original half and opponent. These retrospective estimates did not affect promotion.

[Exact replay intervention and fixture outcomes](pooled-replays.json) · [First panel and component controls](../sketch5-mb-physical-joint-ppo/components.md) · [Replicated full games and team matrix](teams.md)
