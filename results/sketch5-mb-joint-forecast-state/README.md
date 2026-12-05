# Correcting visible Protect streaks and switch hazards in joint planning

The original candidate made 985 search calls in the 128 validation games. A visible Protect streak occurred on 286 calls and Spikes or Stealth Rock on 0. The native probe checked the estimated board against two real Showdown move requests and the HP lost on switching.

| Public board used for search | Weighted full-game score | Change from original, points [paired 95%] |
|---|---:|---:|
| Original | 61.19% | Reference |
| Protect corrected | 61.10% | -0.08 [-2.44, +2.10] |
| Spikes and Stealth Rock restored | 61.19% | +0.00 [+0.00, +0.00] |
| Both changes | 61.10% | -0.08 [-2.44, +2.10] |

All revised forecasters fell short of the one-point promotion threshold.

[Protocol](protocol.md) · [Native simulator checks](native-probe.json) · [Exact team pairs, fours, opponents and seeds](inputs.json) · [Matched scores and exposure per fixture](selection.json) · [League verification](verified.json)
