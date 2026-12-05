# Does learning both partners’ choices improve full-game play?

Four-command feedback changed the searched score by **+2.62 pp (-1.05 to +6.21)** relative to the matched two-command control. Each training arm uses 473 shared boards, 3,784 terminal outcomes and 16,384 on-policy PPO decisions per seed. Both update the final actor and critic transformer blocks, output heads and rank-24 interaction. The extra simulation-based loss updates the pair scorer. The four-command arm spends two draws on each cell and includes an interaction regression term. The two-command control spends four draws on each of two moves with the partner fixed.

| Policy | Actor | With fixed three-turn search | Searched difference vs Carol’s round 2 (paired 95% interval) |
|---|---:|---:|---:|
| Carol’s round 2 | 44.0% | 58.9% | Reference |
| Two commands | 40.4% | 56.6% | -2.27 pp (-5.99 to +1.48) |
| Four commands | 41.3% | 59.2% | +0.35 pp (-3.41 to +4.04) |

| Frozen opponent | Weight | Two-command PPO | Four-command PPO |
|---|---:|---:|---:|
| released-bc | 11.7% | 82.8% | 84.4% |
| independent-ppo | 11.7% | 72.7% | 77.3% |
| round2-reference | 11.7% | 66.4% | 69.5% |
| champion-heuristic | 32.5% | 45.3% | 49.2% |
| champion-bc-reply | 32.5% | 49.2% | 50.0% |

Each score covers 640 full games from BC preview on 16 disjoint roster pairs played in both directions, against five frozen opponents with seeds 2–5. The comparisons pair game, lineups, side and RNG. The intervals resample the 16 roster pairs, conditional on these four training seeds. Inference uses eight root candidates, eight public-information worlds and three turns.

## What transferred to held-back boards?

Of 4 original reversals on 59 eligible boards, 2 repeated in the same direction with eight additional draws. The new draws identified 5 total reversals. These probes hold each underlying simulator world fixed and resample continuation choices. Every training position is excluded from this probe.

| Policy | Correct conditional preferences | Both sides of observed reversals correct | Changed first choice within the four vs parent |
|---|---:|---:|---:|
| parent | 35/58 | 0/5 | 0/59 |
| two | 35/58 | 0/5 | 6/59 |
| four | 34/58 | 0/5 | 7/59 |

The four-command head got the direction of the interaction right on 155/188 training positions with nonzero effects. On held-back positions with the original four-draw labels, it got 12/23. The two-command control got 112/188 and 16/23, respectively.

The follow-up asks whether a network can learn the value of a complete joint order using more independent rollouts, public features of the acting and targeted Pokémon, and gradient updates through the transformer. The full-game league remains the primary outcome.

[Exact team matrices and actual training schedules](../sketch5-mb-seventy/team-matrices.json) · [Score by seed and fixture](../sketch5-mb-seventy/four-vs-two-screen.json) · [Verification and model fingerprints](verification.json) · [Locked study protocol](protocol.md)
