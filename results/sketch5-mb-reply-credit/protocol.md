# Can the learner anticipate both opposing commands?

Replay the first 4,096 search-aware PPO decisions per training seed on Sketch5. Match the original seats, teams, previews, actions, observations and terminal outcomes. Label only turns when the opponent had a simultaneous request. The eight command categories are pass, switch, Protect, damage aimed at either opposing slot, spread damage, targeted support, and other. Ground truth comes from the submitted simulator commands during training. Prediction sees only the candidate’s pre-move observation. The opponent identity, submitted commands, hidden roster selection and hidden spreads are excluded from the predictor inputs.

Use the round-2 transformer’s contextual representations of the two opposing active Pokémon and the public board. Hold out the 64 training-validation rosters at both seats, dropping mixed-split games when testing prediction transfer. Compare log loss and per-class accuracy to a reference that only knows the empirical label frequencies for each slot. Track direct attacks separately. Collect labels strictly from training fixtures before considering the neural predictions as inputs to a coordinated PPO policy.

