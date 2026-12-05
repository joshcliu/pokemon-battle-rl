# Could learning opponent style improve move prediction?

| Model | Exact opposing pair | Supported joint log loss |
|---|---:|---:|
| Original fitted mechanics | 35.67% | 2.2283 |
| One additional shared calibration | 35.68% | 2.2256 |
| True opponent identity supplied | 35.83% | 2.1633 |

Knowing the opponent changed exact-pair accuracy by +0.16 points relative to the fitted mechanics predictor. This fell below the two-point threshold for pursuing an opponent classifier that only sees public history. The diagnostic uses the same roster-disjoint 996 decisions across four checkpoints.

[Prespecified diagnostic](protocol.md) · [Decision and fitted-model averages](decision.json)
