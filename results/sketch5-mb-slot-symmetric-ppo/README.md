# Averaging PPO across active-slot coordinates

On 48 fitting-roster positions we mapped the four equivalent coordinate systems back to the native legal joint commands. All eligible positions passed round-trip action checks, native coordinate parity, and normalization. We then tested the same weights and simulator budget over 128 full games for each player.

| Use of coordinate averaging | Weighted selection score | Paired change vs incumbent, points [95%] | Fitting audits with different shortlist / eligible |
|---|---:|---:|---:|
| None | 67.92% | Reference | Reference |
| Two outside PPO proposals | 69.54% | +1.62 [-5.52, +8.94] | 33 / 33 |
| Protected six and outside two | 70.60% | +2.69 [-5.35, +10.65] | 33 / 33 |

The promoted player scored 66.79% on 640 frozen league games. Its paired change vs the 65.94% incumbent was +0.85 points [-5.22, +6.94].

[Protocol](protocol.md) · [Native coordinate checks](identity.json) · [Exact team pairs, native fours and results](selection.json) · [Roster key](../sketch5-mb-competitive-final-ppo/team-matrix.md) · [Frozen league verification](verified.json)
