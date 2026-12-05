# Predict opposing joint commands with a PPO battle policy

On 256 fitting matchups the selected PPO weights were 25% on turns 1–2 and 25% thereafter. The rest of the move prior came from BC. The same frozen seed-4 round-2 PPO transformer supplied every opponent forecast.

On 996 decisions from 64 separate validation matchups, exact-pair accuracy moved from 35.19% to 36.01%. Supported joint log loss moved from 2.263 to 2.227 across 982 decisions. Each metric averages over the four deployment seeds and weights fixtures equally within opponent.

On 128 full validation games the incumbent scored 61.19% and the calibrated policy scored 58.83%. The paired change was -2.35 points [95% interval -6.42, +1.62].

The full-game change fell below the one-point promotion threshold.

[Protocol](protocol.md) · [Public forecast fit](fitted.json) · [Exact validation teams, seats, native fours and outcomes](selection.json) · [Exact league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league outcome](verified.json)
