# Joint PPO for the two allied Pokémon

**Keep the incumbent for league play.** PPO with the auxiliary opponent-prediction task scored 64.92% on 128 selection games. On the separate frozen league it scored **60.91%**, versus **63.29%** for the incumbent. The paired difference was -2.38 pp [-5.61, +0.98]. The 70% threshold for independent confirmation was missed.

One actor selects both allied moves and targets from eight legal pairs that search has evaluated. PPO updates this final choice from the game outcome. All three arms played 256 opening games per seed, using checkpoint seeds 2–5, a schedule drawn from 274 fitting rosters, native BC preview on each side and the incumbent search budget. The belief arm also trained a public opposing-move predictor and passed its expected move embedding to the actor. A third arm added 1,216 matched terminal outcomes per seed for alternative allied commands. Those outcomes are additional supervision.

| Challenger | Weighted selection score | Fresh 640-game development score |
|---|---:|---:|
| Incumbent | 60.29% | 63.29% |
| Terminal PPO | 60.29% | — |
| PPO + opponent prediction | 64.92% | 60.91% |
| PPO + prediction + paired returns | 60.29% | — |
| PPO prediction also guides simulated replies | 58.83% | — |
| Paired PPO prediction also guides simulated replies | 55.58% | — |

The 128 games comprise 64 different reciprocal roster pairs and 57 teams. There are 32 games per seed. The league uses 16 separate fixed roster pairs in both directions, with 128 games per opponent across the four seeds. A draw counts as half a win. Repeated use of the development league makes comparisons exploratory. [Exact selection team matrix, fours and species](team-matrix.md) · [640-game opponent and team schedule](../sketch5-mb-contextual-reply-learning/team-matrices.json)

| Opponent | League weight | Incumbent wins / 128 | Belief PPO wins / 128 |
|---|---:|---:|---:|
| released-bc | 11.67% | 111 | 108 |
| independent-ppo | 11.67% | 101 | 98 |
| round2-reference | 11.67% | 84 | 89 |
| champion-heuristic | 32.50% | 73 | 69 |
| champion-bc-reply | 32.50% | 70 | 65 |

## What the forecast contributed

On the 128 selection games, setting the selected actor's forecast embedding to zero scored 64.19%. Replacing it with the same checkpoint's fitting-set mean scored 64.92%. The constant-mean version changed 2 full transcripts, improving 0 results and worsening 0. This intervention leaves the learned encoder and all PPO weights intact. It tests the influence of the live input. [Matched inference interventions](../sketch5-mb-belief-input-ablation/README.md)

On 64 separately held-out boards with eight natural continuations per command, belief PPO changed the greedy command on 13.8% of decisions. Its greedy branch effect was -2.03 pp [-4.38, -0.16]. Masking the forecast moved 0.28% of action probability on average. The direct neural forecaster predicted the complete visible opposing move-and-target pair correctly on 4.63% of held-out decisions versus 29.17% for the incumbent's legal reply model after applying frozen opponent weights. [Matched forecast measurements](../sketch5-mb-residual-reply-ppo/README.md) · [Learning curves and matched terminal outcomes](branch-learning.md)

A separate test attached the stronger legal forecast directly to tactical features for Protect, switching and targeting. Its 128-game score was 59.08%, versus 60.29% for the incumbent. [Tactical features and matches](../sketch5-mb-forecast-joint-credit/README.md) · [Strategic reply weighting at the same search budget](../sketch5-mb-simultaneous-response/README.md)

## What happened when the two training choices were separated?

On 128 new, reciprocal full games, the incumbent scored 65.25%. With the forecast input masked, terminal PPO scored 59.08% and turning on the auxiliary loss scored 59.81%. With forecast input enabled, PPO without the auxiliary loss scored 58.27% and the complete belief model scored 60.62%. The paired interaction between the two factors was +1.62 pp [-8.69, +11.85]. All four checkpoints used the same 256 training games per seed.

[Complete 2×2 results and paired comparisons](../sketch5-mb-belief-training-factorial/README.md) · [Fresh roster matrix and actual native fours](../sketch5-mb-belief-training-factorial/team-matrix.md) · [First different moves in a win and a loss](forecast-differences.md) · [Original frozen-league verification](verified.json)
