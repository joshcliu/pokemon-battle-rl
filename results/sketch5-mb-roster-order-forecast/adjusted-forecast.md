# Opponent forecasts with the deployed reply adjustment

The same 996 decisions from 128 archived validation games were scored using the learned reply adjustment for each fixture's assigned seed. All eight legal public worlds are fixed, and neither forecast changes the trajectory.

| Input to the learned correction | Supported negative log likelihood ↓ | Exact joint order, all decisions |
|---|---:|---:|
| Alphabetical slots | 2.240 | 35.09% |
| Six public roster encodings | 2.177 | 37.08% |

The change in exact prediction was +1.99 points [+0.45, +3.42]. The likelihood change was -0.063 [-0.094, -0.038]. Intervals resample the two trajectories of a fixture together within opponent.

[Raw policy diagnostic](README.md) · [Matched full games](full-games.md) · [Team and seed matrix](team-matrix.json) · [Results by opponent](adjusted-forecast.json)
