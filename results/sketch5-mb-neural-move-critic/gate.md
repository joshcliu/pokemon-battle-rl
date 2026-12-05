# How much of the loss comes from overriding search too often?

With the linear intervention rule and neural replacement ranking the player went 179–0–77 for 69.26% weighted. It changed 140 of 1654 eligible decisions. It picked a different replacement than the linear chooser on 72 of those changes.

| Matched reference | Weighted change, points [95%] | Improved | Worsened |
|---|---:|---:|---:|
| Ordinary search | +2.59 [-0.17, +5.48] | 12 | 5 |
| Independent linear chooser | +0.41 [-0.81, +2.03] | 2 | 1 |
| Neural critic ranks moves | +7.34 [+0.93, +13.72] | 47 | 28 |

The intervention rule is identical on a given board. A different replacement can change which boards the players visit next. This exploratory comparison reuses the primary development panel.

[Primary comparison](README.md) · [Follow-up protocol](gate-protocol.md) · [Paired outcomes](gate.json)
