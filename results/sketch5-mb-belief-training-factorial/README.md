# Which part of joint PPO helps on fresh teams?

Every policy chooses a joint command for both allies after the same incumbent search. All four PPO cells began from the same publicly pretrained weights. Each played 256 opening games per seed in four rounds. We varied whether revealed opposing actions train the shared network and whether the allied move scorer can read its predicted opposing-action embedding. The four cells have the same terminal win reward, updates, action temperature, training matchups and native previews.

| Auxiliary forecast loss | Forecast input masked | Forecast input present |
|---|---:|---:|
| Off | 59.08% | 58.27% |
| On | 59.81% | 60.62% |

The incumbent scored 65.25% in the same 128 games. The new panel has 64 previously unused reciprocal roster pairs, 32 games per checkpoint seed and five frozen opponents.

| Matched comparison | Difference, percentage points [95%] | Improved / worsened fixtures |
|---|---:|---:|
| Turn on loss, input masked | +0.73 [-5.69, +7.15] | 11 / 10 |
| Turn on loss, input present | +2.35 [-5.83, +10.56] | 17 / 14 |
| Turn on input, loss off | -0.81 [-7.46, +5.69] | 12 / 13 |
| Turn on input, loss on | +0.81 [-6.42, +7.79] | 10 / 9 |
| Interaction of both factors | +1.62 [-8.69, +11.85] | — |

No policy gained the full point required for league promotion.

The paired intervals resample entire reciprocal pairs within opponent and condition on the four checkpoints. Both the input-only and loss-only treatments change the full training trajectory after the initially shared batches.

[Protocol](protocol.md) · [Exact rosters, sides, seeds and training schedule](inputs.json) · [All submitted fours and game outcomes](selection.json) · [Optimizer parity](parity.json) · [Run and budget checks](audit.json) · [Frozen league](verified.json)
