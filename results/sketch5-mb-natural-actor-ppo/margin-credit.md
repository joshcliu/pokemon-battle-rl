# Where is there evidence for coordinated move selection?

The median gap between the incumbent's two highest scores among the four measured commands on fitting boards was 0.0479. We applied that public threshold to the 64 held-out positions. On each position we fitted the joint and additive move values from four matched terminal draws and scored both choices on the other four, over all 70 splits. The incumbent supplied later turns.

| Incumbent margin | Positions | Joint minus incumbent, points | Additive minus incumbent, points | Joint minus additive, points [paired 95%] |
|---|---:|---:|---:|---:|
| close | 26 | -0.87 | +0.27 | -1.13 [-2.51, -0.21] |
| clear | 38 | +6.23 | +5.36 | +0.87 [-0.81, +2.69] |

Choosing an action with trial outcomes is available during simulator training. These branch estimates measure the value of collecting such feedback at a known board. A deployed actor must predict that choice on new boards from public information. Intervals resample fixtures within opponent and condition on the eight draws.

[Per-position public margins, move orders and paired estimates](margin-credit.json) · [Full-game results](README.md)
