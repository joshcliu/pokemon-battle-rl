# How should search sample an opposing move pair?

Every variant uses the same learned opponent model, six model-assigned worlds, two heuristic worlds and three simulated turns. The selection panel used 128 complete games per variant on 64 training-validation matchups. Both sides used their original native four.

| Decoder | Weighted selection score | Change from independent samples, points [95%] |
|---|---:|---:|
| Independent samples | 59.31% | Reference |
| Most probable legal pair | 61.19% | +1.87 [-5.27, +8.94] |
| Six probability strata | 58.19% | -1.12 [-7.46, +5.69] |

Most probable legal pair advanced under the one-point selection rule and scored **63.29%** on the separate 640-game frozen league. Its paired change from ordinary sampling on those games was +2.54 [-1.91, +7.39] points.

[Prespecified selection rule](protocol.md) · [Validation team matrix and wins](selection.json) · [Verified league result](verified.json) · [Exact league teams and lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)
