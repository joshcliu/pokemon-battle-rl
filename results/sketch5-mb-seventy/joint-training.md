# What joint training changed

[Staged joint training and terminal move values](staged-joint-training.md)

[Joint training at a fixed rollout budget, shared heads and hidden-stat experiments](rollout-precision-and-beliefs.md)

[Training both heads on turns where their choices interact](joint-sampling.md)

[Newest joint training, paired PPO and transformer comparisons](onpolicy-search-credit.md)

The highest weighted development score in this series was **70.93%** for Tournament stat profiles in reply prediction. Each score uses 640 complete games from native team preview, including both seats, four checkpoint seeds, 16 roster pairings, and five opponents. The screen has been reused across experiments.

The target requires 70% on the screen and on a separate 1,280-game confirmation. No candidate in this series has cleared both thresholds.

| Policy | League score | Change from original contextual actor, points [paired 95%] |
|---|---:|---:|
| Contextual actor with original BC replies | 59.95% | Reference |
| Learned opposing replies | 60.75% | +0.79 [-3.45, +5.25] |
| Terminal-return gate for switching reply models | 58.54% | -1.42 [-5.41, +2.46] |
| Condition the second opposing move on the first | 60.75% | +0.79 [-3.55, +5.42] |
| Average over the first opposing move | 61.44% | +1.48 [-3.05, +6.39] |
| Transformer reply head, per-ally scores | 58.90% | -1.05 [-5.32, +3.41] |
| Transformer reply head, paired scores | 58.10% | -1.86 [-6.21, +2.59] |
| Most probable joint opponent reply | 63.29% | +3.33 [-1.46, +8.35] |
| Counterfactual returns for each allied command | 58.24% | -1.71 [-7.12, +3.89] |
| Counterfactual returns with a partner interaction | 58.59% | -1.37 [-6.03, +2.91] |
| Allied critic trained on incumbent positions | 61.48% | +1.53 [-3.68, +6.56] |
| Allied critic trained on incumbent and challenger positions | 61.73% | +1.77 [-3.51, +6.96] |
| Reply-conditioned allied payoff | 62.04% | +2.08 [-3.56, +7.85] |
| Learned terminal return for mandatory replacements | 63.29% | +3.33 [-1.36, +8.25] |
| PPO conditioned on opposing moves | 60.91% | +0.96 [-4.21, +6.42] |
| Average the opponent forecast over six roster orderings | 63.94% | +3.98 [-1.80, +9.81] |
| Two outside PPO moves ranked by simulated value | 65.94% | +5.98 [+1.17, +10.84] |
| All policy proposals averaged over active-slot coordinates | 66.79% | +6.84 [+1.58, +11.76] |
| Transformer selection between deployed PPO and search | 67.92% | +7.96 [+2.36, +13.48] |
| Average allied and opposing coordinates in the final PPO move choice | 66.54% | +6.58 [+1.11, +12.35] |
| PPO search restoring prior knockouts in native damage | 69.60% | +9.65 [+3.50, +15.58] |
| Jointly trained proposer with frozen search selection | 70.59% | +10.63 [+4.03, +17.44] |
| Tournament stat profiles in reply prediction | 70.93% | +10.98 [+4.57, +17.43] |
| Separate expanded-menu heads | 68.33% | +8.38 [+1.86, +14.93] |

## What to train

**Predict the opposing pair from the board.** Held-out exact-pair accuracy improved from 27.96% to 35.67% across 996 decisions. On 128 other full-game trajectories using the prediction-validation rosters, letting the planner see the actual committed opposing command changed its weighted score from 53.40% to 69.79%, a gain of +16.40 points [+8.27, +24.83]. The advance-information experiment is outside the league and cannot be used during play. [Opponent-model results](../sketch5-mb-contextual-reply-learning/README.md) · [Information diagnostic](../sketch5-mb-reply-information/README.md)

**Measure whether explicit move coupling adds anything.** For the small reply model, retaining partner dependence changed full-game score by -0.69 [-1.45, -0.09] points relative to the marginal control with the same coefficients. In the transformer comparison the paired head changed score by -0.80 [-2.65, +1.14] points relative to the per-ally head. [Paired sampling control](../sketch5-mb-joint-response/README.md) · [Transformer ablation](../sketch5-mb-transformer-reply/README.md)

**Train our allies on identifiable counterfactuals.** The direct policy-gradient learners reused 121 distinct fitting boards and 33 validation boards at real disagreements. Only 18 fitting and 3 validation boards contained all four measured crossed orders in the deployed shortlist. On validation, the interaction changed branch score by +0.00 points relative to the additive model. [Allied actor experiment](../sketch5-mb-own-joint-improvement/README.md)

**Test coordination using full-game rewards.** Three generations of episodic policy search adjusted the strength of the allied joint-command prior and the learned opposing reply model together. The independent fitting-roster factorial measured a combined change of -0.17 points [-5.69, +5.44]. [Full factorial](../sketch5-mb-joint-policy-calibration/README.md) · [Sampling alternatives](../sketch5-mb-reply-selection/README.md)

**Distill the informed planner into a public actor.** This experiment labeled every shortlisted move across 1,444 distinct fitting turns, including 940 where the extra partner interaction could be estimated. Selection used public-play decisions on separate rosters. [Teacher, students and full-game outcomes](../sketch5-mb-privileged-joint-teacher/README.md)

Supplying the true opponent identity to five separate move calibrations changed held-out exact-pair accuracy by +0.16 points. [Opponent-style diagnostic](../sketch5-mb-opponent-style/README.md)

The later-turn experiment trained the opponent policy used after the first simulated move. Its four-way ablation varied learned versus heuristic play and modal versus sampled replies on matched full games. [Later opposing turns and selection results](../sketch5-mb-joint-continuations/README.md)

## A replay where the opposing pair mattered

MB27 faced MB393 against the frozen heuristic-search champion, checkpoint seed 3, simulator seed 1855100920. On turn 3, both opposing Pokémon targeted slot 1 with Dragon Claw and Sucker Punch. The ordinary planner chose Muddy Water plus Dragon Pulse. With advance knowledge it used Protect in slot 1 and kept Dragon Pulse against the same target. The ordinary full-game trajectory lost and the informed one won. Later actions could also change. [Paired move logs](../sketch5-mb-reply-information/verified.json)

## Learning both allied moves from complete counterfactuals

The modal-reply planner supplied 174 fitting positions and 70 roster-disjoint validation positions. Each had two legal commands per ally, all four combinations in the incumbent shortlist, and eight matched terminal draws per combination. Across 7,808 finished battles, both learning methods used the same outcomes. On the 640-game league, adding a learned partner interaction changed full-game win rate by +0.35 [-2.34, +3.14] points relative to the shared per-Pokémon correction. [Counterfactual training and league results](../sketch5-mb-crossed-allies/README.md)

A companion pilot changed the last two of the eight proposals to include more complete partner combinations. [Proposals, usage and full-game outcomes](../sketch5-mb-partner-proposals/README.md)

A direct policy-improvement step optimized expected terminal wins over the same four commands with a penalty for departing from the incumbent. [Joint actor and validation outcomes](../sketch5-mb-crossed-policy-iteration/README.md)

We also tested the allied planner against its two most probable opposing move pairs on fresh training-roster games. [Two-reply validation and league decision](../sketch5-mb-two-reply-planning/README.md)

On the 70 held-out crossed positions, telling the existing planner the opposing order in advance changed its selected move on 16 positions. Its measured branch-win change was +0.94 points [-0.94, +2.97]. [Paired informed-search diagnostic](../sketch5-mb-crossed-reply-information/README.md)

Training the same allied critic with half its positions supplied by a frozen challenger changed the 640-game score by +0.24 [-3.32, +4.02] points relative to all-incumbent collection. Both arms used equal terminal-game budgets. [Full-game scores and exact fixtures](../sketch5-mb-mixed-rollin/README.md) · [Same-board and cross-matchup transfer](../sketch5-mb-mixed-rollin/transfer.md)

On 58 positions reached after a challenger deviation, using the challenger for the later turns of training continuations changed fresh-draw win score by -0.95 points [-2.50, +0.51]. [Continuation-policy comparison](../sketch5-mb-followup-policy/README.md)

Calibrating a frozen PPO transformer to predict opposing orders changed the planner’s score by -2.35 points on 128 paired validation games. [Forecast accuracy and validation games](../sketch5-mb-ppo-reply-prior/README.md)

Adding the opposing champions’ rankings of alternative joint commands to their executed commands changed full-game validation by -0.08 points relative to fitting executed commands alone. [Teacher supervision and exact game matrix](../sketch5-mb-reply-search-distillation/README.md)

Training on all eight combinations of four allied moves and two opposing replies changed full-game validation by +0.81 points when the critic could distinguish the replies. [Crossed payoff experiment and fixtures](../sketch5-mb-joint-payoff/README.md)

A critic specialized to mandatory replacements scored 62.73% on the matched 128-game validation panel, versus 61.19% for the incumbent. [Learned reserve decisions](../sketch5-mb-replacement-policy/README.md)

On 256 new reciprocal full games the combined critics scored 56.31% and their incumbent scored 55.86%. [Matched factorial, roster pairs and lineups](../sketch5-mb-payoff-and-replacement/README.md)

With eight natural terminal draws per action available, adding forced-reply labels changed the full-game validation score by +0.00 points [-3.90, +3.90]. [Natural terminal credit and fresh-draw comparisons](../sketch5-mb-natural-payoffs/README.md)

Allowing terminal wins to train the opponent forecast through the allied command value changed score by +2.35 points [+0.00, +5.44] against the detached-gradient control on 128 full games. [Game-return gradient experiment](../sketch5-mb-joint-return-gradient/README.md) · [Transfer from forced to natural replies](../sketch5-mb-natural-payoffs/transfer.md)

At equal terminal-outcome budgets, training on four times as many distinct positions changed full-game score by +3.73 points [-3.33, +10.63] relative to using four times as many draws on each position. [Training breadth experiment](../sketch5-mb-natural-breadth/README.md) · [Fresh-draw label quality](../sketch5-mb-natural-payoffs/draw-budget.md)

Training the proposal transformer's final block and joint-command head using PPO with matched natural continuations changed full-game validation by +0.00 points [+0.00, +0.00] compared with terminal PPO at an equal outcome budget. [Actor checkpoints, team matrix and validation results](../sketch5-mb-natural-actor-ppo/README.md)

Learning action-dependent contributions for the three simulated turns scored 59.73% on 128 matched validation games, versus 61.19% for the incumbent's weights. [Horizon ablation and exact fixtures](../sketch5-mb-learned-horizon/README.md)

Correcting public Protect streaks and entry hazards in search scored 61.10% on 128 paired full games, versus 61.19% with the archived board reconstruction. [Native simulator checks and frozen-policy comparison](../sketch5-mb-joint-forecast-state/README.md)

[PPO learning curves on held-out joint commands](../sketch5-mb-natural-actor-ppo/learning.md) · [Individual move and partner credit](../sketch5-mb-natural-actor-ppo/partner-credit.md)

Calibrating the PPO logit update selected a multiplier of 4 and changed expected branch win score by +0.09 points on separate fitting fixtures. [Update-size experiment and full-game gate](../sketch5-mb-ppo-step-size/README.md)

On 256 reciprocal games, changing only the shortlist to PPO scored 55.86%, changing only the final action prior scored 56.68%, and changing both scored 56.68%. Their matched incumbent scored 55.86%. [Proposal and final decision experiment](../sketch5-mb-ppo-shortlist/README.md)

[First differing commands in the two wins](../sketch5-mb-ppo-shortlist/changed-games.md) · [Action changes on the 128-game panel](../sketch5-mb-natural-actor-ppo/search-traces.md) · [Where trial returns identify better joint moves](../sketch5-mb-natural-actor-ppo/margin-credit.md)

Training the final choice among the eight searched commands scored 60.29% with terminal PPO, 64.92% with a public opponent forecast, and 60.29% with the forecast plus paired terminal returns. The matched incumbent scored 60.29%. [Full-game results, search variants and team assignments](../sketch5-mb-belief-action-ppo/README.md)

[Checkpoint-by-checkpoint changes in joint moves and branch returns](../sketch5-mb-belief-action-ppo/branch-learning.md)

Updating PPO on terminal returns for four legal alternatives outside the incumbent shortlist changed full-game score by +0.00 points [+0.00, +0.00] relative to the original PPO ordering, with the original final policy prior. [Fresh full games, independent-draw comparisons and exact teams](../sketch5-mb-ppo-alternative-moves/README.md)

Restoring earlier knockouts inside search scored 71.33%, correcting Last Respects in move ranking scored 70.52%, and combining them scored 70.60%. The frozen selector scored 69.79% on those fixtures. [Native mechanics check and matched full games](../sketch5-mb-fallen-allies/README.md)

Using the lower tenth percentile of fitted action values changed full-game score by -5.44 points [-11.04, +0.08] versus selecting by their mean. [Independent matched teams and conservative RL comparison](../sketch5-mb-pessimistic-proposals/README.md)

Training the two outside PPO proposals on independently scored coverage reached 64.19% on 128 new full games. Their mean-return control scored 60.85% and the 67.92% incumbent scored 63.46% on those fixtures. [Native counterfactuals, move-pool diagnostics and exact matchups](../sketch5-mb-champion-proposal-coverage/README.md)

Changing the physical slot labels while training the override actor and averaging those labels during play produced an interaction of +0.81 points [+0.00, +2.44] on a separate 128-game panel. [Training and scoring factorial with exact matchups](../sketch5-mb-augmented-joint-actor/README.md)

Averaging the final trained PPO actor over allied slots scored 70.60%, and averaging both sides scored 71.42%. Native PPO scored 69.79% on the same 128 fixtures. [Coordinate disagreements, final commands and matched games](../sketch5-mb-final-order-symmetry/README.md)

Learning when to execute the shared PPO actor's joint order on real search disagreements scored 71.42% with public search features and 71.50% with the transformer. Fixed search scored 69.96% and always executing PPO scored 69.79% on the same 128 games. [Matched terminal outcomes, paired intervals and exact teams](../sketch5-mb-terminal-override/README.md)

Training PPO on partner-sensitive turns changed full-game score by -0.73 points [-4.79, +3.33] compared with uniformly sampled turns from the same champion games. [Equal-budget final-action PPO and all teams](../sketch5-mb-competitive-final-ppo/README.md)

With returns from all four checkpoint seeds pooled, action-conditioned credit changed full-game PPO score by +0.00 points [+0.00, +0.00] relative to cross-fitted state-value credit. [Terminal predictors, actor fits and exact matchups](../sketch5-mb-action-value-credit/README.md)

On a third independent selection panel of 256 games per policy, the frozen shared PPO player changed score by -0.36 points [-4.02, +3.25]. [All three panels, exact matchups and league decision](../sketch5-mb-joint-actor-replication/README.md)

Isolating the public correction of the joint PPO scorer yielded 68.08% on full games. The transformer correction alone scored 68.98%. [Matched actor ablation and league results](../sketch5-mb-final-actor-components/README.md)

After limiting critic gradient magnitude, removing the part opposing the policy gradient changed full-game score by +0.00 points [+0.00, +0.00]. [Exact third-update replay, all teams and win rates](../sketch5-mb-actor-first-joint-ppo/README.md)

The interaction between averaging allied PPO and opposing-reply coordinates was +5.60 points [-2.67, +14.12]. [Two-sided factorial and exact teams](../sketch5-mb-two-sided-slot-symmetry/README.md)

[How often the three joint commands produce different terminal outcomes under the same randomness](../sketch5-mb-competitive-final-ppo/terminal-credit.md) · [Causal single-turn replay interventions](../sketch5-mb-competitive-final-ppo/matched-replays.md)

[Held-out win-probability calibration on exactly the same boards](../sketch5-mb-onpolicy-final-critic/critic-calibration.md)

With PPO collecting complete games under the deployed search policy, sharing the value gradient with the actor changed score by +0.00 points [+0.00, +0.00] versus the matched detached-critic learner. [On-policy training curves, games and team matrix](../sketch5-mb-onpolicy-final-critic/README.md)

Choosing the planner once at the opening scored 68.00% for clipped PPO and 68.81% for ridge regression across 128 selection games. The fixed incumbent scored 67.92%. [Opening choices, exact teams and matched full-game outcomes](../sketch5-mb-matchup-ppo-router/README.md)

Averaging PPO across active-slot labels scored 69.54% when applied to the two additional proposals and 70.60% when applied to all eight. The matched baseline scored 67.92%. [Legal action checks and full games](../sketch5-mb-slot-symmetric-ppo/README.md)

[Opponent reserve probabilities on sheets with publicly identifiable leads](../sketch5-mb-hidden-reserve-belief/public-results.md)

Both predicted signs of a partner-dependent preference appeared in actual terminal outcomes on 3 of 26 held-out boards. [Four-command terminal audit](../sketch5-mb-verified-partner-reversals/README.md)

Across the six ways to offer two outside moves, search could execute different moves on 8 of 32 held-out boards. Giving PPO the executed move’s terminal return changed branch score by +0.00 points [+0.00, +0.00] relative to training on the two proposals’ average return. [Search-aware PPO and matched controls](../sketch5-mb-search-aware-proposals/README.md) · [Terminal credit by opponent](../sketch5-mb-search-aware-proposals/credit.md)

Allowing an ahead or behind player to put different weights on unfavorable and favorable simulated worlds changed paired terminal score by +1.62 points [+0.00, +4.88] on separate boards. [Fitted risk rule and full-game gate](../sketch5-mb-world-risk-ppo/README.md)

Learning the value of projected positions from actual terminal outcomes, including reserve matchups, changed full-game score by +0.08 points [-3.08, +3.25] against the frozen leaf evaluator. [Identical proposals and simulated worlds](../sketch5-mb-terminal-leaf-values/README.md)

Limiting the trained chooser to the public candidate pair on which it received terminal feedback changed full-game score by -3.73 points [-8.27, +0.81] against the updated forecast alone. [On-policy collection, six-arm comparison and fresh team matrix](../sketch5-mb-public-proposal-returns/README.md)

Giving fourfold weight to opposing moves that changed the informed allied response changed full-game score by +0.85 points [-1.78, +3.53] against uniform training on 256 matched games. [Four forecasters and exact team matrix](../sketch5-mb-decision-weighted-replies/README.md)

[Opposing move and target errors on influential turns](../sketch5-mb-decision-weighted-replies/error-analysis.md) · [Choosing three replies by estimated cost](../sketch5-mb-decision-weighted-replies/reply-shortlist.md)

Training the opponent forecast and adding a terminal-trained allied chooser changed full-game score by -3.49 points [-9.33, +2.40] versus freezing both. [Four-way gameplay comparison and counterfactual terminal wins](../sketch5-mb-reply-conditioned-returns/README.md)

On 996 held-out replay decisions, the allied chooser changed 280 moves. Of those, 225 were outside the original and informed choices used to design the paired training comparisons. [Action coverage](../sketch5-mb-reply-conditioned-returns/action-coverage.md) · [Independent terminal draws](../sketch5-mb-reply-conditioned-returns/return-reliability.md)

Training the partner head with the same opponent forecasts used in deployment changed full-game score by +0.17 points [-5.44, +5.69] relative to using its original training forecasts. Both models used the same terminal outcomes. [Joint actor and forecaster comparison](../sketch5-mb-aligned-partner-training/README.md)

Retraining the learned opponent adjustment on six public roster encodings scored 61.02% on the same 128 games, versus 61.58% with the previous learned weights. [Joint reply training, control and full-game scores](../sketch5-mb-roster-reply-training/README.md)

Averaging the public opponent encoding across six roster orderings scored 61.58% on 128 matched games, against 60.29% for the same planner using alphabetical slots. [Forecast accuracy](../sketch5-mb-roster-order-forecast/README.md) · [Full-game comparison and team matrix](../sketch5-mb-roster-order-forecast/full-games.md)

With the deployed learned reply correction, the same change raised exact opposing-order accuracy from 35.09% to 37.08%. [Paired public predictions](../sketch5-mb-roster-order-forecast/adjusted-forecast.md) · [Turns where knowing the reply changed play](../sketch5-mb-roster-order-forecast/decision-relevance.md) · [Two complete paired replays](../sketch5-mb-roster-order-forecast/replay-examples.md)

At 4,096 terminal outcomes per training arm, moving the joint head from 128 boards to 512 changed full-game score by +1.94 points. On the 512-board fit, adding the partner interaction changed score by +2.92 points versus the additive head. [Paired intervals, team lineups and league decision](../sketch5-mb-wide-partner-credit/README.md)

[Which partner-dependent preferences repeated on new simulator draws](../sketch5-mb-wide-partner-credit/credit-reliability.md)

On a fresh 128-game panel, training the auxiliary forecast loss with its input masked scored 59.81%. Using the forecast as input without its auxiliary loss scored 58.27%. The full belief model scored 60.62% and terminal PPO scored 59.08%. [Full training factorial and matched uncertainty](../sketch5-mb-belief-training-factorial/README.md)

Attaching threat forecasts to individual allied actions in the all-actions policy update scored 57.54% with masked threat features, 60.46% with neural predictions, and 59.08% with the incumbent's legal predictions. [Matched terminal credit and full games](../sketch5-mb-forecast-joint-credit/README.md)

At identical trained belief-PPO weights, the live forecast scored 64.92% on the selection games. Replacing its actor input with the fitting-set mean scored 64.92% and changed 2 of 128 complete game transcripts. [Input ablation, both directions of changed results and all fixtures](../sketch5-mb-belief-input-ablation/README.md)

Within the original eight-world budget, allowing the opposing reply distribution to respond to our mixed policy changed 1.25% of greedy allied moves on the four-command diagnostic. Its paired win-score change was +0.00 points relative to fixed reply probabilities on identical simulations. [Simultaneous-response experiment](../sketch5-mb-simultaneous-response/README.md)

On the same public positions, correcting the incumbent's legal reply distribution changed negative log likelihood from 2.120 to 2.339. Direct neural prediction scored 4.307. [Forecast and gameplay comparison](../sketch5-mb-residual-reply-ppo/README.md)

On 64 new roster pairings in both directions, correcting high-margin search choices with individual move values scored 65.90%, adding the partner interaction scored 62.73%, and the incumbent scored 66.62%. [Fresh full games and all team assignments](../sketch5-mb-confident-joint-correction/README.md)

The paired terminal branches borrow the credit-assignment idea of varying one ally’s command while holding the other fixed. Our deployed actor controls both Pokémon. Training a public actor from a better-informed teacher also has precedent in simulator-based imitation learning. [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926) · [Learning by Cheating](https://proceedings.mlr.press/v100/chen20a.html)

[Exact training and evaluation team matrix, seeds, and submitted fours](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [All league experiments](README.md)
