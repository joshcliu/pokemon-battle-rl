# Experimental work

These are the pilots and working notes behind the Pokémon doubles project. For the final planner, start with the [held-out team evaluation](../results/sketch5-mb-opponent-search/README.md). The [study index](../results/README.md) covers the other completed comparisons.

| Question | What to open |
| --- | --- |
| Could a PPO policy learn to play doubles from scratch? | [Starter pilot](pilots/starter/README.md). One training seed, three scripted opponents, a training curve and three battle replays. |
| Did training against several opponents produce a better challenger? | [Opponent-mixture pilot](pilots/opponent-mixture/README.md). Two training seeds, frozen defenders and a broader field of nine bots. |
| Did one PPO update benefit from the planner’s suggested moves? | [Preliminary planner-feedback run](planner-feedback/README.md). Complete standalone games, a partial search evaluation and a comparison with the finished study. |
| Which player habits and held items might the bot miss? | [Doubles strategy notes](strategy-notes/pro-doubles-strategies.md) and [held-item analysis](strategy-notes/pro-item-strategies.md). |
| How could an opponent anticipate the planner’s reply? | [Table-solving opponent design](strategy-notes/table-solver-opponent-plan.md) and its [eventual match results](../results/sketch5-mb-expert-iteration/OPPONENTS.md). |
