# Training and evaluation scripts

The Regulation M-C starter uses the `pokemon-rl` CLI. The final Regulation M-B bot fine-tunes the VGC-Bench policy and adds search during play. [Starter CLI examples](../docs/starter.md) · [Final model setup and reproduction](../docs/vgcbench.md#reproduce-the-final-planner)

| To understand | Start here |
| --- | --- |
| How PPO updates the pretrained battle policy | [PPO update](mb_policy.py) and [shared, per-team and mixture-of-experts training](mb_roster_ppo.py). The [training report](../results/sketch5-mb-team-diversity/README.md) gives team assignments and budgets. |
| How the bot compares moves during play | [Opponent-aware search](mb_opponent_search.py). The [planner report](../results/sketch5-mb-opponent-search/README.md) compares the standalone policy, one-turn search and three-turn search. |
| How the held-out win rate was calculated | [Matched-game evaluator](confirm_mb_opponent_search.py) and [saved games](../results/sketch5-mb-opponent-search/confirmation/games.csv.gz). |
| How we trained from the planner’s own choices | [Expert iteration](mb_expert_iteration.py) and [planner feedback during PPO](mb_expert_feedback_ppo.py). |
| How to compare a challenger against earlier bots | [Five-opponent league](mb_benchmark_league.py) and [paired comparison](compare_mb_benchmark_league.py). The [league protocol](../results/sketch5-mb-benchmark-league/README.md) defines the score. |

For another experiment, find its report in the [study index](../results/README.md). Individual reports give their setup, run commands and required artifacts.
