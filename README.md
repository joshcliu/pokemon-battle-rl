# Pokémon battle RL

Joshua Liu and Carol Li · MIT 6.7920 final project

Can a policy trained on human Pokémon battles learn to win more often with an unfamiliar team? We fine-tuned VGC-Bench’s behavior-cloned (BC) policy with PPO in simulated doubles battles. At team preview our planner chose four of six Pokémon. During play it used the frozen policy’s move probabilities and game mechanics to propose joint actions, then simulated possible replies before picking a move for each active Pokémon.

## Results on held-out teams

We reserved 16 Regulation M-B tournament teams, played all 64 cross-group matchups in both directions and alternated seats. Each cell below covers 8,192 games across four training seeds. The two planners used the same opening lineups.

| Battle policy | Win rate vs. original BC | Win rate vs. independent PPO |
| --- | ---: | ---: |
| Sample moves from PPO, use BC team preview | 57.41% | 52.14% |
| Search lineups and simulate one turn | 78.94% | 73.75% |
| Add predicted opponent replies and simulate up to three turns | **85.07%** | **80.00%** |

PPO won 4,703 of 8,192 games against its initialization with the same preview policy on both sides. The three-turn planner won 6,969 games on that schedule (95% interval 81.86–87.85%). A later actor swap on the same teams scored 87.81% with the original BC actor inside the planner. The test measures performance in the pinned Showdown simulator. [Team matrix and game records](results/sketch5-mb-opponent-search/README.md) · [Actor-swap experiment](results/sketch5-mb-bc-planner/README.md)

The five-opponent league tests the bot against earlier policies and two frozen search champions. A round-2 policy with rule-based search scored 58.9% on the weighted league benchmark over 640 games. [League opponents, weights and matchups](results/sketch5-mb-benchmark-league/README.md)

## Where to start

- **Check the headline win rate.** Count wins directly from the archived games using Python’s standard library. The same guide covers restoring the weights and replaying the full evaluation. [Reproduction instructions](docs/vgcbench.md#reproduce-the-final-planner)
- **Train a starter policy.** The Regulation M-C environment includes scripted opponents, a PPO trainer and replay export. [Setup and CLI examples](docs/starter.md)
- **Follow a research question.** The [study index](results/README.md) covers rewards, team transfer, lineup selection, expert iteration and the league. The [experimental folder](experimental/README.md) holds early pilots, preliminary runs and strategy notes.

## Code and data

| Path | Contents |
| --- | --- |
| [src/pokemon_rl/](src/pokemon_rl/) | Starter environment, observations, legal actions, PPO and the command-line interface |
| [simulator/](simulator/) | Showdown bridge and battle search |
| [scripts/](scripts/README.md) | Entry points for training the battle policy, running the planner and scoring the benchmark |
| [teams/](teams/) | Starter teams and tournament rosters |
| [tests/](tests/) | Unit and simulator integration tests |

[Checkpoints and game archives](docs/sketch5-artifacts/README.md) · [Experiment plan](docs/experiment-plan.md) · [Related work](docs/literature.md) · [AI assistance disclosure](AI_USAGE.md)

This is an independent research project. Upstream Showdown, poke-env and VGC-Bench retain their respective licenses and attribution.
