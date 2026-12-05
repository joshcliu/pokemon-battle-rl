# Combining the four frozen round-2 transformers

The first candidate takes the arithmetic mean of the four round-2 transformers’ legal joint-command probabilities. Each transformer sees the same player observation. The outer checkpoint seed selects the original mechanics coefficients, leaf function and battle schedule as usual. This fixed ensemble has four actor forward passes per decision; its four evaluation seeds share the same neural prior. It makes one eight-candidate, eight-world, three-turn search call per searchable decision.

A second candidate learns a public-state router to mix those same four action distributions. Train its small head with observed terminal results of four candidate orders in training-only branches. Weight by the frozen opponent mixture. Optimize expected win over the four measured commands plus a KL penalty toward equal expert weights; the router never receives an opponent identity, matchup ID or private simulator information. Fit a separate model for each seed on fixture bootstraps of the training rosters. The released BC preview is frozen for all arms.

Score both candidates on matched full games regardless of proxy validation. Use the existing 640-game screen and the independent 1,280-game confirmation if a candidate reaches 70%. Hold out all final-reserve rosters. The frozen external search, raw game rules and incumbent evaluations stay identical.

