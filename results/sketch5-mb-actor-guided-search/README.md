# Can a better PPO actor guide three-turn search?

The three-layer distilled actor won **1,777 of 2,048 games (86.77%)** against released BC when it supplied the shortlist. The one-layer distilled actor, using the same search, won **1,462 (71.39%)**. The full actor gained **15.38 percentage points** (paired 95% interval **+9.38 to +21.78**). Against the original three-layer PPO, distillation gained wins in all four seeds for an overall difference of **+2.69 points** (−2.25 to +7.13).

| Actor | Playing alone | Actor-guided search | Search wins / games | Search win rate, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Original three-layer PPO | 60.74% | 84.08% | 1,722 / 2,048 | 79.69–88.23% |
| Three-layer PPO distilled from search | 62.16% | 86.77% | 1,777 / 2,048 | 82.47–90.77% |
| One-layer PPO distilled from search | 41.46% | 71.39% | 1,462 / 2,048 | 64.36–77.93% |
| Three-layer distilled PPO after the on-policy feedback update | 60.21% | 86.67% | 1,775 / 2,048 | 82.32–90.67% |

The full distilled actor outscored the one-layer version on all 12 assigned learner rosters. The additional on-policy update lost two games in aggregate relative to the distilled parent, a paired difference of **−0.10 points (−1.71 to +1.71)**. Its top-eight coverage on the 254-position diagnostic also stayed at 80.9%. These scores apply to the 12-team development matrix. The earlier 16-team confirmation used different rosters and preview.

On its own the distilled policy won 62.16%. Adding search gained 504 wins on the same games (24.61 points, 95% interval +18.36 to +30.57). Search played the actor's first choice in 38.1% of 17,626 successfully searched decisions. It used another move from that actor's shortlist in the remaining 61.9%. On 254 positions held out from fitting, the full distilled actor included the reference planner's choice in its top eight 80.9% of the time, averaged over seeds. The original actor did so 74.2% of the time and the one-layer actor 49.9%.

Each actor ranks all legal pairs of commands for the two active Pokémon. We simulate only its top eight pairs (or every pair if fewer are legal) across eight sampled hidden worlds. The same 23-feature position model evaluates the resulting positions after one, two, and three turns, weighted 0.45, 0.30, and 0.25. Among commands within 0.01 of the best modeled score, we play the actor's highest-ranked command. On forced switches, unsupported positions, or fewer than two valid simulation worlds, we play its first choice. The 0.01 tolerance was fixed before evaluation. No hand-built tactical score enters the shortlist.

The actor proposes commands again at every real decision. Within each simulated branch, the existing opponent model supplies the initial reply, and the simulator's common continuation policy plays out later turns for both sides. [Move selection](../../scripts/mb_actor_guided_search.py) · [Simulated continuations](../../simulator/public_reply_search.cjs)

## Actors

| Actor | Starting weights | Additional training |
| --- | --- | --- |
| Original PPO | Seed-matched 262,144-step PPO checkpoint | None |
| Distilled PPO | Same original checkpoint | Six epochs on 1,638 three-turn planner choices |
| One-layer distilled PPO | Same original checkpoint, keeping its first attention block | Same labels, optimizer, epochs, minibatches, and full-size reference policy as distilled PPO |
| Distilled PPO with search feedback | Three-layer distilled PPO | One on-policy batch of 128 new games per seed, followed by three epochs of clipped PPO and supervision from its own actor-guided search |

The original and distilled actors have 1,741,074 actor parameters. The one-layer actor has 949,522. These counts include all four experts and exclude the separate critic. The compressed actor inherits its embeddings, first attention block, router, experts, and action head. This measures one practical way to compress the trained actor. A one-layer model trained from its first pretraining step could perform differently. [Initial training data and full roster assignments](../sketch5-mb-actor-distillation/training-matchups.csv)

The feedback stage uses new games on the training roster pools against released BC. The actor samples the action actually played. On roughly one in three decisions its own three-turn search also supplies a training target. This keeps terminal rewards on-policy and prevents the search choice from contaminating the PPO likelihood ratio. Returns use +1 for a win, −1 for a loss, and 0 for a draw. We use the existing frozen critic as the advantage baseline, GAE with γ = 0.99 and λ = 0.95, a PPO ratio clip of 0.2, a 0.25 search imitation coefficient, a 0.005 entropy bonus, and Adam at 0.00001. Search uses the same 23-feature position model after the update. [Feedback training implementation](../../scripts/mb_actor_search_feedback.py)

Across all four seeds, the feedback batch contained 5,084 on-policy decisions and 1,440 usable search labels. The actors won 310 of the 512 training games. [Seed 2 training matchups](feedback-games-2.csv) · [Seed 3](feedback-games-3.csv) · [Seed 4](feedback-games-4.csv) · [Seed 5](feedback-games-5.csv)

## Exact evaluation matrix

| Group A | Group B |
| --- | --- |
| MB566, MB482, MB561, MB296 | MB252, MB475, MB380, MB140, MB330, MB291, MB549, MB463 |

These are development rosters. The learner pilots every A team against released BC on every B team, then the actors exchange roster assignments. The opponent always uses its released BC battle policy. Both players use native BC preview. We verify both ordered lineups against the archived game for every actor, along with the roster assignment, seed, and seat. Four training seeds (2–5) × 32 roster pairs × two directions × eight games give 2,048 games per actor. The actor-only comparisons disable search and take the most probable legal joint command. All intervals use the same paired crossed bootstrap over both roster axes, training seeds, and replicates within seat. [Game-level outcomes](games.csv.gz) · [Per-team counts](per-team.csv) · [Intervals and paired comparisons](summary.csv)

The search budget per eligible decision is identical across actors. Games can visit different positions after the first divergent move, with different lengths, numbers of legal moves, and successful branches. We record realized candidate–world counts and the actor rank selected by search. A separate diagnostic checks whether each actor's top eight contain the original BC planner's choice on the same 254 excluded training-roster positions. [Search decisions](search-diagnostics.csv) · [Shortlist diagnostic](shortlist-audit.csv)

## Reproduction

In the configured Sketch5 environment with the [distilled checkpoints and labels](../sketch5-mb-actor-distillation/README.md) available, run the following commands from the project root.

```sh
.venv/bin/python scripts/mb_actor_search_feedback.py --workers 8
.venv/bin/python scripts/mb_actor_guided_search.py --workers 40 --include-feedback
```
