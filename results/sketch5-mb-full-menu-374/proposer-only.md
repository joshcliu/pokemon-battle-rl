# Use the new joint proposer and let search choose the final move

The additional policy won 172, drew 0, and lost 84 of 256 matched games for a weighted score of 66.62%. The same jointly trained proposer supplied the shortlist to both players. Only the final move selector differed.

| Paired comparison | Change, points [95%] | Improved | Worsened |
|---|---:|---:|---:|
| New proposer with ordinary choice vs Ordinary search | -0.04 [-1.63, +1.54] | 2 | 2 |
| New proposer with ordinary choice vs Joint eight-move heads, 374 boards | -1.82 [-4.54, +0.85] | 5 | 10 |

[Primary comparison](README.md) · [Registered ablation](proposer-only-protocol.md) · [Fixture-level results](proposer-only.json)
