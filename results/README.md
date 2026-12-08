# Experiment results

Each study directory contains its report and the supporting records. Each report identifies the teams and opponents used to calculate its win rates.

| Research question | Experiments |
| --- | --- |
| Can PPO and search pilot unfamiliar tournament teams? | [Held-out test](#held-out-tournament-teams) · [Actor and critic controls](#actor-and-critic-controls) |
| Can the bot learn from a planner? | [Expert iteration](sketch5-mb-expert-iteration/README.md) · [Distillation and self-play](#distillation-and-self-play) |
| What happens against opponents that also search? | [Five-opponent league](#five-opponent-doubles-league) · [Joint-training leaderboard](sketch5-mb-seventy/joint-training.md) |
| How did the early design choices hold up? | [Rewards and team transfer](#rewards-and-team-transfer) · [Battle history and model size](#battle-history-and-model-size) · [Team preview](#playing-a-familiar-team-and-choosing-the-opening-four) · [VGC-Bench training](#vgc-bench-training) |

## Held-out tournament teams

Our frozen three-turn planner won **6,969 of 8,192 games (85.07%, 95% interval 81.86–87.85%)** against the released VGC-Bench behavior-cloned (BC) player. We reserved two groups of eight Regulation M-B tournament teams, played every cross-group pairing in both directions, and alternated simulator seats. Each of four independently trained policies played all 16 assigned teams.

| Second held-out evaluation | Games per method | Original PPO | First planner | Three-turn planner |
| --- | ---: | ---: | ---: | ---: |
| Tournament teams vs. released BC, both roster assignments | 8,192 | 57.41% | 78.94% | **85.07%** |
| Our Sun Room team vs. released BC on each tournament team | 1,024 | 57.71% | 83.20% | **87.01%** |
| Tournament teams vs. independently trained PPO, both roster assignments | 8,192 | 52.14% | 73.75% | **80.00%** |

The bot first simulates lineups to choose its two leads and two reserves. During play, a frozen PPO policy and learned tactical preferences propose moves for both active Pokémon. The planner compares up to eight joint moves across eight possible hidden states, predicts the opponent’s first reply, and uses a learned value function to score the next three turns. The three-turn planner gained **6.13 percentage points** over the first planner on the same tournament games (paired 95% interval +3.45 to +9.13).

One opponent sheet, MB502, had an itemless Talonflame. We recorded a preview-reader fix before viewing the results. Excluding games against that sheet gives 84.77%. Counting every affected game as a loss gives 79.47%. [Final report and exact team matrix](sketch5-mb-opponent-search/README.md) · [All 52,224 game records](sketch5-mb-opponent-search/confirmation/games.csv.gz) · [Restore the policies and reproduce the evaluation](../docs/vgcbench.md#reproduce-the-final-planner)

## Follow-up experiments

- **Expert iteration.** Training the planner's policy and value on its own searched choices raised its win rate on a third reserved tournament matrix from 84.24% to **86.07%** against BC (+1.83, interval −0.20 to +4.06) and from 79.47% to 82.12% against the independent PPO (+2.65, +0.49 to +4.86). Against VGC-Bench's random, max-base-power and simple-heuristics bots it won 99.41%, 94.24% and 86.13%. [Expert-iteration report](sketch5-mb-expert-iteration/README.md)
- **Opponents that only react.** BC with other team previews, PPO exploiters trained against the planner, and four style bots left the round-2 planner at 80–88%, with no reliable drop.
- **Opponents that search.** A fair mirror of the planner's search, using BC instead of our policy and sampling our hidden sets, cut its win rate to **58.84%**. A table-solving bot that predicts our reply and mixes its moves scored the same (58.06%). [Opponent report](sketch5-mb-expert-iteration/OPPONENTS.md) · [Loss analysis](sketch5-mb-expert-iteration/loss-analysis/README.md)
- **Planner feedback during PPO.** Starting from round 2, one update with planner targets at weight 0.25 tied outcome-only PPO in standalone play. At weight 1.0 it gained three wins in 1,024. [Both feedback weights and paired comparisons](expert-feedback-ppo/README.md)
- **Win-chance reward shaping** had no reliable effect at 4,096 to 262,144 decisions. [Shaping report](sketch5-mb-winprob-shaping/README.md)

### Actor and critic controls

A [paired actor swap on the same 16 test teams](sketch5-mb-bc-planner/README.md) reran the preview and three-turn planner with the released BC actor. It won 87.81% versus 85.07% with our PPO-tuned actor, a gain of 2.73 percentage points (paired 95% interval +0.07 to +5.44).

With the BC actor and both ordered lineups fixed, the [paired critic comparison](sketch5-mb-ppo-critic/README.md) scored the same simulated branches with the PPO value head and the 23-feature model. The PPO critic won 86.13% versus 87.81%, a paired difference of −1.67 percentage points (95% interval −3.92 to +0.56).

### Distillation and self-play

We also trained the original PPO battle actor to imitate three-turn search decisions. Playing without search and with matched BC lineups, the actor won 62.16% versus its original 60.74% on 12 development teams. The paired gain was 1.42 percentage points (95% interval −4.54 to +7.23). [Standalone actor results and team matrix](sketch5-mb-actor-distillation/README.md)

When each actor nominated the top eight moves for the same three-turn search, the full distilled PPO won 86.77%, original PPO won 84.08%, and the one-layer distilled PPO won 71.39% on those 12 development teams. The full distilled actor led the one-layer actor on all 12 teams, gaining 15.38 points (paired 95% interval +9.38 to +21.78). A further PPO update using terminal outcomes and search feedback won 86.67%. [Actor-guided search experiment and exact team matrix](sketch5-mb-actor-guided-search/README.md)

Four generations of rolling self-play produced a 52.15% head-to-head win rate against PPO trained for the same 16,384 extra decisions against a fixed copy of the starting actor (1,024 games, 95% interval 46.19–57.32%). With search against released BC, the rolling actor won 85.21%, the fixed-opponent actor won 85.74%, and the starting actor won 86.77%. [Self-play results and exact team matrix](sketch5-mb-iterative-selfplay/README.md)

## Five-opponent doubles league

We also evaluate complete battles against released BC, an independent PPO bot, Carol’s round-2 actor and two frozen search champions. Both players use native BC team preview. The league assigns 65% of the score to the champions. Our joint-training studies compare how PPO proposes moves for both active Pokémon, how the critic assigns them credit and how well those choices transfer to fresh matchups. [Joint-training findings](sketch5-mb-seventy/joint-training-findings.md) · [League leaderboard](sketch5-mb-seventy/joint-training.md) · [Opponent weights and exact team matrix](sketch5-mb-benchmark-league/README.md)

On the same 256 full games, ordinary search scored 66.67%, an eight-move chooser with independently trained heads scored 63.57%, and jointly trained heads scored 62.89%. Joint training changed the weighted score by −0.69 points relative to independent training (paired 95% interval −2.68 to +1.34). [Eight-move run and paired results](sketch5-mb-full-menu-credit/README.md) · [Exact team matrix](sketch5-mb-first-disagreement/teams.md) · [Download checkpoints and game records](../docs/sketch5-artifacts/README.md)

With the eight-move chooser trained on the same 374 positions as the narrow chooser, independent heads won 178 of 256 games (68.85% weighted), joint heads won 177 (68.45%), and ordinary search won 172 (66.67%). Independent training gained 2.19 points over ordinary search (paired 95% interval −0.66 to +5.23). All six net wins came against the three opponents that played without search. The independent heads matched ordinary search against both frozen search champions. [Matched 374-position study](sketch5-mb-full-menu-374/README.md) · [Proposer-only comparison](sketch5-mb-full-menu-374/proposer-only.md) · [Single-turn rollout diagnostic](sketch5-mb-full-menu-374/opportunity.md) · [Exact teams and submitted fours](sketch5-mb-first-disagreement/teams.md) · [Weights and native game records](sketch5-mb-full-menu-374/artifacts.md)

On the same 256 games, a neural action-value critic used to rank the eight searched moves scored 61.92%. A separate policy optimized against its predicted rewards scored 61.15%. Letting the linear chooser decide when to intervene and using the neural critic to select the replacement scored 69.26%, compared with 68.85% for the linear chooser alone. The paired difference was +0.41 points (95% interval −0.81 to +2.03). [Critic architecture and full games](sketch5-mb-neural-move-critic/README.md) · [Predicted and observed move gains](sketch5-mb-neural-move-critic/ranking.md) · [Intervention control](sketch5-mb-neural-move-critic/gate.md) · [Models and game records](sketch5-mb-neural-move-critic/artifacts.md)

On a fresh 512-game replication, ordinary search scored 66.51%, the linear chooser 66.14%, and the frozen hybrid 65.10%. A trust rule trained on 1,072 paired terminal continuations scored 65.51%. The frozen hybrid lost 1.04 points relative to the linear chooser (paired 95% interval −2.05 to −0.06). The trust rule recovered two games relative to the hybrid. [Fresh comparison](sketch5-mb-critic-trust-replication/README.md) · [Exact teams](sketch5-mb-critic-trust-replication/teams.md) · [Labels, coefficients and game records](sketch5-mb-critic-trust-replication/artifacts.md)

On the same 512 games, spending extra search on the two moves disputed by the linear chooser and neural critic won 336 games versus 342 for ordinary search at exactly matched per-game simulation counts. The weighted scores were 65.13% and 66.30% (paired difference −1.18 points, 95% interval −3.33 to +0.97). Concentrating the second half of the budget on those two moves also lost one game relative to spreading it across all eight. [Budget-matched experiment](sketch5-mb-disagreement-search-budget/README.md) · [Exact team matrix](sketch5-mb-critic-trust-replication/teams.md) · [Native records and budget caps](sketch5-mb-disagreement-search-budget/artifacts.md)

## Rewards and team transfer

The [four-seed reward comparison](sketch5-rewards/README.md) includes
the win rates, per-seed gains, and follow-up experiments.
In the [longer reward study](sketch5-long-rewards/README.md), the two
rewards scored within 0.38 percentage points at 65,536 decisions. Terminal
win/loss led by 5.44 points at 262,144 decisions and won all four seed comparisons.

The [opponent diversity study](sketch5-opponent-diversity/README.md)
compares damage-bot training, switching-bot training, and a 50/50 mixture on
four matched training seeds. Each final checkpoint plays the held-out setup bot
on the same 100 battle seeds. Damage-bot training won 74.75% against setup,
ahead of the 50/50 mix at 64.50% and switching-bot training at 58.75%.
The [experiment plan](../docs/experiment-plan.md)
and [related work](../docs/literature.md) describe the research question.

The [learner-roster transfer experiment](sketch5-roster-transfer/README.md)
gives each policy Sun and seven previously unpiloted tournament teams. It compares
Sun training with uniform sampling from 15 other rosters, and scores the untrained
weights on the same battles. Tournament training won 22.55% on held-out teams
versus 18.00% for Sun training and 4.95% for the untrained policies.

The [Sun fine-tuning study](sketch5-roster-finetuning/README.md) compares
those Sun checkpoints with scratch training after 16,384, 65,536 and 262,144
additional decisions on the 15 tournament teams. It tracks win rates on the
practice teams, the seven held-out teams and Sun.

### Battle history and model size

The [Transformer PPO study](sketch5-transformer-rosters/README.md) compares
one- and eight-decision histories against the 65,536-step feedforward baseline
on those same seven held-out teams.

The [policy-size experiment](sketch5-policy-size/README.md) widens both
architectures to about 1.74 million parameters and measures held-out battle wins
and how targeting changes when the opposing Pokémon's type advantages switch sides.
Its full-battle Transformer uses `--transformer-chunks full`: each of four heads
can attend to every visible learner decision since the beginning of the current battle.

The [action and replay analysis](sketch5-action-diagnosis/README.md)
follows the full-battle policy through wins and losses, measures transfer at three
training checkpoints, and tests how targets, move order and available history
change the outcomes of the same 5,600 held-out games.

The [move-slot training study](sketch5-move-slots/README.md) compares
fixed and independently shuffled move slots at 65,536 and 262,144 PPO decisions.
It reports unaided wins, move-order sensitivity and targeting on all 15 familiar
and seven held-out learner teams.

### Playing a familiar team and choosing the opening four

In the [fixed-team league experiment](sketch5-fixed-league/README.md),
a full-history PPO Transformer playing MC461 won 99.08% across twelve calibrated
bot–roster matchups. The report includes both playable policies, opponent weights,
and all 4,800 fresh-seed results for each policy.

The [counter-training experiment](sketch5-counterleague/README.md) fine-tunes that
Transformer on four new teams and trains PPO opponents against its frozen weights.
A single challenger won 94.65% in team mirrors. A second single network kept MC461
against every opponent and won 91.60%. Each result covers 4,000 fresh battles.

The [challenger transfer test](sketch5-challenger-transfer/README.md) evaluates
those policies against the previous bots on the original seven test teams.
On the five teams absent from counter-training, the mirror challenger won 29.58%,
its parent 17.76%, and the earlier feedforward PPO 40.72%.

The [MC461 comparison](sketch5-mc461-vs-seven/README.md) instead keeps every
learner on MC461 and gives the seven test rosters to the previous bots. Across
75,600 matched games, the original Transformer scored 82.42%, the mirror challenger
80.07%, and the MC461-trained challenger 80.96%.

The [checkpoint and opponent-mixture study](../experimental/pilots/opponent-mixture/README.md)
measures when those gains appeared and tests four new 8,192-step PPO continuations.
Mixing in earlier opponents improved broad performance on one training seed and
lowered it on the other. The weaker seed's regression persisted under sampled moves.

The [team-preview experiment](sketch5-preview/README.md) freezes the MC461 battle
Transformer and tries all 90 lead-pair and reserve-pair combinations against each of
22 opposing rosters. A separate preview head learns from the 15 training rosters and
faces the best training-selected fixed lineup on seven held-out rosters.

The [expanded preview experiment](sketch5-preview-expanded/README.md) adds 45
regional rosters with the same frozen MC461 battle policy. The new head recovered
64.84 percentage points against MC405. Across the seven held-out rosters it won
71.43%, behind the original four at 82.18%.

## VGC-Bench training

External cross-play uses the authors' published behavior-cloned VGC-Bench policy and
three benchmark heuristics. The [MC461 transfer test](sketch5-vgcbench/README.md)
covers 12 external rosters and seven previous rosters. The [M-B training study](sketch5-vgcbench-mb/README.md)
evaluates a legal MC461 variant with open sheets on the benchmark simulator.
The [BC-opponent training study](sketch5-vgcbench-bc/README.md) compares four
matched 65k PPO runs against the previous league-trained models on those 12 teams.

The [M-B post-training pilot](sketch5-mb-posttraining-pilot/README.md) compares battle PPO and two preview optimizers on familiar and unseen rosters, with a separate test that swaps roster assignments.
The [HP and knockout ablation](sketch5-mb-reward-factorial/README.md) crosses the two intermediate signals with PPO and AWAC and measures roster-balanced held-out wins and sweeps.
The [shared, per-team and top-2 MoE PPO comparison](sketch5-mb-roster-ppo/README.md) matches the training decisions per roster and uses the same frozen lineup selector in training and evaluation.
The [262k training and routing experiment](sketch5-mb-long-ppo/README.md) tests longer training, expert-bank size and the number of active experts.
The [team diversity experiment](sketch5-mb-team-diversity/README.md) compares shared PPO and four-expert top-2 routing after training on four or sixteen learner rosters with the same 262k budget.
The [team preview PPO experiment](sketch5-mb-preview-ppo/README.md) tests whether learning the leads and reserves improves on BC preview with the battle policy frozen.

The [Regulation M-B battle policy study](sketch5-mb-policy-iteration/README.md) compares terminal-reward learning, simulated lineup selection, and in-battle planning across reciprocal tournament matchups and a newly built Sun Room team. The [four-seed scorecard](sketch5-mb-policy-iteration/scorecard.md) also reports transfer to an independently trained opponent.
The first planner won 77.17% on its [first independent 16-roster evaluation](sketch5-mb-policy-iteration/confirmation/README.md). We retired those rosters and reserved a new set of 16 before selecting the three-turn planner on development games.
[Reproduce the VGC-Bench experiments](../docs/vgcbench.md).
