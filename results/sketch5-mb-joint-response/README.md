# Does modeling coordinated replies help us win?

The candidate uses the same contextual transformer to choose both allied moves. We changed how its search predicts the opposing pair. One model adjusts the second opposing move given the first, allowing it to learn focus fire or Protect with an attack. As a control, we averaged over the first move before sampling the second, keeping the same fitted coefficients and reapplying joint legality.

| Opposing reply distribution | Held-out joint log loss | Exact-pair prediction | Full-game league score |
|---|---:|---:|---:|
| Separate move scores | 2.2283 | 35.67% | 60.75% |
| Condition the second move on the first | 2.2252 | 35.72% | 60.75% |
| Average over the first move | 2.2257 | 35.93% | 61.44% |

Across the same 640 full battles, coupling the two moves changed the league score by -0.69 [-1.45, -0.09] percentage points relative to breaking their dependence. The paired interval resamples reciprocal roster matchups across the four fixed training seeds.
The predictors saw the same 640 training and validation games. The prediction columns use 996 roster-disjoint decisions and average the four trained checkpoints. All three battle policies use the same eight proposals, eight worlds and three turns.

| Opponent | Separate | Conditional | Averaged | Conditional minus averaged, games improved / regressed |
|---|---:|---:|---:|---:|
| released-bc | 85.94% | 85.16% | 85.16% | 0 / 0 |
| independent-ppo | 78.12% | 78.91% | 78.91% | 0 / 0 |
| round2-reference | 67.19% | 67.19% | 68.75% | 0 / 2 |
| champion-heuristic | 49.22% | 49.22% | 50.00% | 1 / 2 |
| champion-bc-reply | 54.69% | 54.69% | 55.47% | 0 / 1 |

Neither challenger reached the 70% screen threshold for independent confirmation.

[Policy inputs and evaluation protocol](protocol.md) · [Paired results and checkpoint metrics](verified.json) · [Exact teams and both native lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)
