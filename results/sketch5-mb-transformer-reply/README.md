# Training a transformer to predict the opposing pair

Both heads use the active allies, public targets, move embeddings and global token from the same frozen battle transformer. The shared action network scores each option. The joint head also learns how the two selected commands interact. Both train on the same stratified bootstrap of matchups with the same optimization schedule and opponent weights.

| Predicted reply | Held-out joint log loss | Exact-pair prediction | Full-game score | Change from mechanics predictor, points [95%] |
|---|---:|---:|---:|---:|
| BC logits and public move mechanics | 2.2283 | 35.67% | 60.75% | Reference |
| Contextual per-ally scores | 2.2368 | 34.85% | 58.90% | -1.85 [-4.01, +0.24] |
| Contextual scores with partner interaction | 2.2404 | 34.68% | 58.10% | -2.65 [-5.55, +0.40] |

Learning the interaction changed the league score by -0.80 [-2.65, +1.14] points relative to the same shared architecture with separate ally scores. All three policies use the same four seeds and play full native-preview games against five opponents. The interval resamples reciprocal roster matchups.

| Opponent | Mechanics | Contextual per-ally | With partner interaction |
|---|---:|---:|---:|
| released-bc | 85.94% | 85.94% | 83.59% |
| independent-ppo | 78.12% | 78.12% | 76.56% |
| round2-reference | 67.19% | 68.75% | 67.97% |
| champion-heuristic | 49.22% | 43.75% | 43.75% |
| champion-bc-reply | 54.69% | 53.91% | 53.12% |

Neither challenger reached the 70% development threshold.

[Protocol](protocol.md) · [Verified results](verified.json) · [Exact training and evaluation teams and lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)
