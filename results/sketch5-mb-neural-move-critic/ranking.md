# Does the critic recognize a better move?

On 374 roster-excluded positions, the point critic selected an alternative on 292 incumbent menus. It picked the highest predicted terminal score with a one-point minimum gain. Each alternative and the original move had three matched endings, all with the same subsequent policy.

| Difference after one move | Points [paired 95%] |
|---|---:|
| Predicted gain | +7.18 [+6.60, +7.77] |
| Observed gain | -0.31 [-3.42, +2.82] |
| Prediction minus observation | +7.49 [+4.34, +10.64] |

Each board supplied one observation. The intervals resample boards within opponent and checkpoint seed. The full-game player adds a bootstrap uncertainty penalty, uses the independent proposer, and makes repeated decisions from preview.

[Full-game comparison](README.md) · [Decisions and paired outcomes](ranking.json)
