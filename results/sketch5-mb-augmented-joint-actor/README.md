# Active-slot augmentation during joint policy training

The same 220 physical fitting positions trained both policies. Each augmented learner saw every coordinate system twice per board in eight epochs. Of 660 alternate training encodings, 0 required the native fallback. All five players started from native preview on the same 128 new full-game fixtures.

| Training and play | Weighted full-game score | Difference vs native learner, points [paired 95%] | Joint PPO orders accepted / offered |
|---|---:|---:|---:|
| Fixed search | 64.35% | — | — |
| Native training, native scoring | 68.33% | — | 74 / 197 |
| Native training, average probabilities | 67.52% | -0.81 [-2.44, +0.00] | 73 / 197 |
| Augmented training, native scoring | 68.33% | +0.00 [+0.00, +0.00] | 67 / 196 |
| Augmented training, average probabilities | 68.33% | +0.00 [+0.00, +0.00] | 74 / 196 |

The interaction between changing coordinates during training and averaging scores during play was +0.81 points [+0.00, +2.44]. Each reciprocal team pair was resampled together within its opponent.

Selected for the frozen league: no alternative.



[Protocol](protocol.md) · [Actor updates and board hashes](views.json) · [All scores and native fours](selection.json) · [Team matrix](team-matrix.md) · [League verification](verified.json)
