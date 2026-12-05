# Isolating the two corrections learned by the joint PPO actor

All four players retain the slot-averaged transformers that propose moves. This test changes the correction to the final simulated score for the three eligible orders. Each player used the same native four Pokémon in each of 128 full games.

| Final scorer | Weighted full-game score | Change vs both corrections, points [95%] |
|---|---:|---:|
| Initial simulated values | 70.52% | — |
| Public and transformer corrections | 69.71% | — |
| Public ten-feature correction only | 68.08% | -1.62 [-6.25, +2.44] |
| Transformer correction only | 68.98% | -0.73 [-7.06, +4.96] |

The interaction between the two trained corrections was +3.17 points [-2.35, +8.94].

Neither isolated scorer gained the one point required over both controls.

[Protocol](protocol.md) · [Fixed-board comparison](../sketch5-mb-onpolicy-final-critic/actor-components.md) · [Full games, lineups and teams](selection.json) · [Team matrix](../sketch5-mb-onpolicy-final-critic/team-matrix.md) · [League verification](verified.json)
