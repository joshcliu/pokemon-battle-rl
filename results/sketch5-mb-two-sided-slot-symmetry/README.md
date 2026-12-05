# Coordinate averaging for both sides of a doubles turn

The twentyfour opponent forecast passed the move-prediction comparison. We crossed it with averaging the ally PPO proposals on 128 matched games across four seeds. Each cell used eight candidate commands, eight public worlds and three turns of search.

| Allied PPO | Opposing forecast | Weighted score |
|---|---|---:|
| Native | Original | 74.50% |
| Averaged | Original | 70.52% |
| Native | Averaged | 71.25% |
| Averaged | Averaged | 72.88% |

Averaging the opponent alone changed score by -3.25 points [-10.15, +3.73].

Adding the opponent average to the averaged ally changed score by +2.35 points [-4.96, +9.58].

The interaction between the two changes changed score by +5.60 points [-2.67, +14.12].

Neither new cell cleared both fixed controls by the required one point.

[Forecast validation](forecast.md) · [Every matchup, seed, four and outcome](selection.json) · [Team matrix and six-Pokémon roster key](../sketch5-mb-onpolicy-final-critic/team-matrix.md) · [League verification](verified.json)
