# Joint training on the frozen doubles league

[Staged joint training and terminal move values](staged-joint-training.md)

[Joint training, rollout allocation and hidden-stat results](rollout-precision-and-beliefs.md)

The best searched development score among these challengers is **70.93%** for Tournament stat profiles in reply prediction. Carol’s round-2 policy scores **58.88%** on the identical games. Their paired difference is +12.05 (+5.98 to +18.26) percentage points. Selecting the highest score across repeated experiments makes it exploratory. The separate confirmation determines whether the model met the 70% target.

Every reported development score uses all 640 paired games, from native team preview through the end of battle. A draw scores half a win. All five opponents, their weights, submitted lineups, checkpoint seeds, seats and battle randomness are matched. The searched policy has eight candidates, eight worlds and three turns. The 16 final-reserve rosters are held out.

Joint training treats a turn as one decision. For instance, Protect plus an attack and a double-target are two distinct legal orders. On a training position we can change the left command, change the right command, or change both, then finish the same battle under matched random draws. A partner interaction appears when changing the left command has a different payoff depending on the right command. A strict reversal is the stronger case where the preferred left command actually switches. The tests below distinguish learning either signal from winning more full games.

| Challenger | Actor only | With search | Searched difference from round 2, points (paired 95% interval) |
|---|---:|---:|---:|
| Carol’s round 2 | 44.0% | 58.9% | Reference |
| Two-command feedback + PPO | 40.4% | 56.6% | -2.27 (-5.99 to +1.48) |
| Four-command feedback + PPO | 41.3% | 59.2% | +0.35 (-3.41 to +4.04) |
| Transformer trained on sampled-prior positions | 41.3% | 55.4% | -3.43 (-7.92 to +1.32) |
| Transformer trained on deployed search positions | 41.5% | 53.4% | -5.48 (-10.96 to +0.07) |
| Terminal-return correction to the searched joint move | 44.0% | 56.7% | -2.21 (-5.56 to +1.26) |
| Shared command head trained on terminal returns | 32.1% | 50.8% | -8.07 (-14.39 to -1.35) |
| Shared command head trained on terminal returns and tactical effects | 39.1% | 58.1% | -0.81 (-7.43 to +6.16) |
| Terminal-only head at the common scale of 28 | 37.8% | 59.6% | +0.76 (-4.11 to +6.05) |
| Terminal-only head with a bounded policy update | 42.4% | 59.3% | +0.46 (-2.03 to +3.05) |
| Tactical head with a bounded policy update | 43.1% | 59.1% | +0.25 (-3.11 to +3.59) |
| Equal mixture of four transformer policies | 43.6% | 56.9% | -1.99 (-6.04 to +2.32) |
| Terminal-return router over four policies | 43.7% | 57.7% | -1.16 (-5.23 to +2.94) |
| Contextual joint-command scorer | 42.9% | 60.0% | +1.07 (-0.79 to +3.02) |
| Contextual joint-command scorer + PPO, 4k | 40.8% | 58.5% | -0.36 (-2.49 to +1.91) |
| Search-prior policy optimization | 42.9% | 59.0% | +0.07 (-4.33 to +4.39) |
| Archived-return action scorer | 43.4% | 58.2% | -0.69 (-4.07 to +2.58) |
| Search-aware PPO, 4k | 40.5% | 57.9% | -1.02 (-3.22 to +1.07) |
| Search-aware PPO, 16k | 38.8% | 56.4% | -2.45 (-6.45 to +1.65) |
| Joint action values before PPO | 44.7% | 58.9% | +0.02 (-2.94 to +3.11) |
| Joint action values + PPO, 4k | 42.7% | 57.9% | -1.02 (-4.93 to +2.49) |
| Uniform cloning of archived searched moves | Round-2 actor | 57.8% | -1.04 (-4.21 to +2.00) |
| Implicit Q-learning on archived searched moves | Round-2 actor | 58.5% | -0.38 (-3.63 to +3.12) |
| Transformer trained on partner-pooled terminal returns | 41.4% | 56.1% | -2.81 (-7.49 to +1.78) |
| Learned shortlist reranking only | Search ablation | 53.7% | -5.14 (-10.42 to +0.26) |
| Learned fallback moves only | Search ablation | 58.8% | -0.09 (-0.27 to +0.00) |
| Contextual scorer with learned opponent replies | 42.9% | 60.7% | +1.87 (-3.01 to +6.77) |
| Same scorer with terminal-return reply selection | 42.9% | 58.5% | -0.35 (-4.99 to +4.39) |
| Model coordinated opponent moves | 42.9% | 60.7% | +1.87 (-3.12 to +6.95) |
| Average the coordinated model over the first opposing move | 42.9% | 61.4% | +2.56 (-2.61 to +7.87) |
| Transformer representation for opposing moves | 42.9% | 58.9% | +0.02 (-5.08 to +5.21) |
| Transformer representation with an opposing move interaction | 42.9% | 58.1% | -0.78 (-5.74 to +4.32) |
| Most probable opposing joint order | 42.9% | 63.3% | +4.41 (-0.88 to +9.62) |
| Per-Pokémon correction trained on complete counterfactuals | 42.9% | 58.2% | -0.64 (-6.32 to +5.21) |
| Same correction plus a learned partner interaction | 42.9% | 58.6% | -0.29 (-4.79 to +4.13) |
| Joint critic trained on incumbent positions | 42.9% | 61.5% | +2.60 (-2.80 to +7.63) |
| Joint critic trained on incumbent and challenger positions | 42.9% | 61.7% | +2.85 (-2.22 to +7.92) |
| Reply-conditioned allied payoff | 42.9% | 62.0% | +3.16 (-2.57 to +8.82) |
| Learned terminal value for mandatory replacements | Unscored | 63.3% | +4.41 (-0.83 to +9.58) |
| PPO conditioned on opposing moves | Unscored | 60.9% | +2.03 (-3.68 to +7.95) |
| Average the opponent forecast over six roster orderings | Unscored | 63.9% | +5.06 (-1.37 to +11.39) |
| Two outside PPO moves ranked by simulated value | Unscored | 65.9% | +7.06 (+1.94 to +11.79) |
| All policy proposals averaged over active-slot coordinates | Unscored | 66.8% | +7.91 (+3.14 to +12.51) |
| Transformer selection between deployed PPO and search | Unscored | 67.9% | +9.04 (+4.03 to +13.92) |
| Average allied and opposing coordinates in the final PPO move choice | Unscored | 66.5% | +7.66 (+2.61 to +13.09) |
| PPO search restoring prior knockouts in native damage | Unscored | 69.6% | +10.72 (+4.93 to +16.31) |
| Jointly trained proposer with frozen search selection | Unscored | 70.6% | +11.71 (+5.42 to +18.30) |
| Tournament stat profiles in reply prediction | Unscored | 70.9% | +12.05 (+5.98 to +18.26) |
| Separate expanded-menu heads | Unscored | 68.3% | +9.45 (+3.03 to +15.91) |

## Why we trained on positions reached by search

Reducing the terminal-only head’s multiplier from 52 to 28 changed its full-game searched score by +8.82 (+5.66 to +12.09) points with identical fitted weights. At a common multiplier, the tactical auxiliary losses changed the score by -1.56 (-5.76 to +2.75) points. With both heads subject to the same conservative probability bounds, the change was -0.20 (-3.03 to +2.29) points. The original comparison confounded the training objective with how strongly the fitted values changed the policy.

Selecting a joint command on three terminal draws and scoring on three independent draws gained 9.10 branch-win points at boards reached by deployed play. The small student fitted with both test rosters excluded recovered +0.34 points. This motivated the matched transformer comparison using eight candidate orders at positions reached by sampling or by deployed search. [Matched policy controls](../sketch5-mb-joint-policy-trust/verified.json) · [Cross-roster student transfer](../sketch5-mb-joint-root-transfer/transfer.json)

The uncertainty intervals resample roster pairings, conditional on these four trained seeds. The 640-game panel is used repeatedly during development. A searched score of at least 70% triggers a separate confirmation on 1,280 games with new pairings of the same 32 development rosters. A claim of meeting the target uses the fresh-pair score separately.

## Learning whether a move works with its partner

Both challengers start at the same parent and use clipped PPO to train the final actor and critic transformer blocks, output heads and rank-24 command-pair scorer. Each of 473 training positions contributes eight terminal simulations to each arm. The two-command model sees four draws for each of two alternatives under one partner command. The four-command model sees two draws in each of four cells. It learns both preferences and a regression target for the change in preference across partner commands. That tests the whole feedback scheme, including the extra regression term.

Four-command minus two-command feedback was **+2.62 (-1.05 to +6.21) percentage points** with search and **+0.90 (-3.69 to +5.05)** playing directly.

Of 473 training positions, 26 showed a reversal on the mean of two draws. In 0 positions, both draws independently showed the same strict reversal. At 208 positions all four commands had identical outcomes within each draw.

On 59 independent-of-training probe positions, 2/4 originally observed reversals repeated in the same direction with eight new continuation draws per cell. All replays begin from each position’s original simulator world. These are fresh continuation choices on the same positions. Some share training rosters. The full-game league uses separate rosters.

| PPO decisions | Policy | Correct conditional rankings | Both moves ranked correctly on repeat-sample reversals |
|---:|---|---:|---:|
| 2048 | parent | 35/58 | 0/5 |
| 2048 | two | 36/58 | 0/5 |
| 2048 | four | 36/58 | 0/5 |
| 8192 | parent | 35/58 | 0/5 |
| 8192 | two | 35/58 | 0/5 |
| 8192 | four | 34/58 | 0/5 |
| 16384 | parent | 35/58 | 0/5 |
| 16384 | two | 35/58 | 0/5 |
| 16384 | four | 34/58 | 0/5 |

## Frozen opponents

| Policy with search | released-bc | independent-ppo | round2-reference | champion-heuristic | champion-bc-reply |
|---|---:|---:|---:|---:|---:|
| Carol’s round 2 | 88.3% | 76.6% | 65.6% | 45.3% | 53.1% |
| Two-command feedback + PPO | 82.8% | 72.7% | 66.4% | 45.3% | 49.2% |
| Four-command feedback + PPO | 84.4% | 77.3% | 69.5% | 49.2% | 50.0% |
| Transformer trained on sampled-prior positions | 85.9% | 73.4% | 65.6% | 41.4% | 48.4% |
| Transformer trained on deployed search positions | 82.0% | 76.6% | 64.1% | 41.4% | 43.0% |
| Terminal-return correction to the searched joint move | 82.0% | 77.3% | 69.5% | 43.8% | 48.4% |
| Shared command head trained on terminal returns | 72.7% | 68.0% | 66.4% | 41.4% | 40.6% |
| Shared command head trained on terminal returns and tactical effects | 77.3% | 66.4% | 71.1% | 50.8% | 50.8% |
| Terminal-only head at the common scale of 28 | 77.3% | 71.1% | 71.1% | 52.3% | 52.3% |
| Terminal-only head with a bounded policy update | 88.3% | 75.0% | 71.1% | 47.7% | 50.8% |
| Tactical head with a bounded policy update | 86.7% | 75.8% | 68.0% | 46.1% | 53.1% |
| Equal mixture of four transformer policies | 82.0% | 82.8% | 70.3% | 43.8% | 46.9% |
| Terminal-return router over four policies | 82.8% | 82.0% | 68.8% | 43.0% | 50.8% |
| Contextual joint-command scorer | 89.8% | 76.6% | 71.1% | 45.3% | 53.9% |
| Contextual joint-command scorer + PPO, 4k | 85.9% | 75.0% | 66.4% | 48.4% | 50.0% |
| Search-prior policy optimization | 85.2% | 76.6% | 67.2% | 47.7% | 51.6% |
| Archived-return action scorer | 81.2% | 77.3% | 70.3% | 45.3% | 51.6% |
| Search-aware PPO, 4k | 88.3% | 75.0% | 67.2% | 45.3% | 50.0% |
| Search-aware PPO, 16k | 87.5% | 75.8% | 68.0% | 42.2% | 48.4% |
| Joint action values before PPO | 87.5% | 76.6% | 68.8% | 46.1% | 51.6% |
| Joint action values + PPO, 4k | 85.2% | 76.6% | 68.8% | 46.1% | 49.2% |
| Uniform cloning of archived searched moves | 82.0% | 77.3% | 68.8% | 46.1% | 50.0% |
| Implicit Q-learning on archived searched moves | 82.8% | 76.6% | 65.6% | 47.7% | 51.6% |
| Transformer trained on partner-pooled terminal returns | 83.6% | 80.5% | 64.1% | 43.0% | 47.7% |
| Learned shortlist reranking only | 82.8% | 76.6% | 64.1% | 42.2% | 43.0% |
| Learned fallback moves only | 88.3% | 76.6% | 64.8% | 45.3% | 53.1% |
| Contextual scorer with learned opponent replies | 85.9% | 78.1% | 67.2% | 49.2% | 54.7% |
| Same scorer with terminal-return reply selection | 84.4% | 74.2% | 71.1% | 46.9% | 50.8% |
| Model coordinated opponent moves | 85.2% | 78.9% | 67.2% | 49.2% | 54.7% |
| Average the coordinated model over the first opposing move | 85.2% | 78.9% | 68.8% | 50.0% | 55.5% |
| Transformer representation for opposing moves | 85.9% | 78.1% | 68.8% | 43.8% | 53.9% |
| Transformer representation with an opposing move interaction | 83.6% | 76.6% | 68.0% | 43.8% | 53.1% |
| Most probable opposing joint order | 86.7% | 78.9% | 65.6% | 57.0% | 54.7% |
| Per-Pokémon correction trained on complete counterfactuals | 82.8% | 75.8% | 66.4% | 47.7% | 50.8% |
| Same correction plus a learned partner interaction | 82.0% | 78.1% | 65.6% | 49.2% | 50.0% |
| Joint critic trained on incumbent positions | 80.5% | 72.7% | 64.8% | 53.9% | 57.0% |
| Joint critic trained on incumbent and challenger positions | 85.9% | 73.4% | 67.2% | 55.5% | 53.1% |
| Reply-conditioned allied payoff | 87.5% | 78.9% | 67.2% | 53.9% | 53.1% |
| Learned terminal value for mandatory replacements | 85.2% | 78.9% | 67.2% | 55.5% | 56.2% |
| PPO conditioned on opposing moves | 84.4% | 76.6% | 69.5% | 53.9% | 50.8% |
| Average the opponent forecast over six roster orderings | 84.4% | 76.6% | 67.2% | 60.2% | 54.7% |
| Two outside PPO moves ranked by simulated value | 82.0% | 79.7% | 72.7% | 59.4% | 59.4% |
| All policy proposals averaged over active-slot coordinates | 81.2% | 77.3% | 76.6% | 60.9% | 60.2% |
| Transformer selection between deployed PPO and search | 84.4% | 78.1% | 75.8% | 61.7% | 61.7% |
| Average allied and opposing coordinates in the final PPO move choice | 84.4% | 76.6% | 74.2% | 62.5% | 57.8% |
| PPO search restoring prior knockouts in native damage | 83.6% | 78.1% | 75.8% | 66.4% | 62.5% |
| Jointly trained proposer with frozen search selection | 85.2% | 81.2% | 77.3% | 64.8% | 64.8% |
| Tournament stat profiles in reply prediction | 85.2% | 80.5% | 78.9% | 66.4% | 64.1% |
| Separate expanded-menu heads | 80.5% | 82.0% | 75.0% | 63.3% | 61.7% |

The contextual scorer won 127/256 against the two archived champions. Holding its results against the other three opponents fixed, 167 outright champion wins would reach 70% on this panel, a gain of 40 wins.

Joint action values + PPO, 4k versus Joint action values before PPO changed the searched score by -1.04 (-3.39 to +1.20) points and the actor score by -2.07 (-5.16 to +0.83).

Contextual joint-command scorer + PPO, 4k versus Contextual joint-command scorer changed the searched score by -1.44 (-4.27 to +1.32) points and the actor score by -2.12 (-4.58 to +0.20).

Search-aware PPO, 16k versus Search-aware PPO, 4k changed the searched score by -1.43 (-6.33 to +2.81) points and the actor score by -1.71 (-6.30 to +3.07).

Terminal-return router over four policies versus Equal mixture of four transformer policies changed the searched score by +0.83 (-2.45 to +4.15) points and the actor score by +0.08 (-3.04 to +3.31).

Shared command head trained on terminal returns and tactical effects versus Shared command head trained on terminal returns changed the searched score by +7.26 (+2.67 to +11.95) points and the actor score by +7.04 (+1.06 to +12.83).

Shared command head trained on terminal returns and tactical effects versus Terminal-only head at the common scale of 28 changed the searched score by -1.56 (-5.76 to +2.75) points and the actor score by +1.33 (-4.78 to +7.45).

Tactical head with a bounded policy update versus Terminal-only head with a bounded policy update changed the searched score by -0.20 (-3.03 to +2.29) points and the actor score by +0.72 (-1.38 to +2.77).

Tactical head with a bounded policy update versus Shared command head trained on terminal returns and tactical effects changed the searched score by +1.06 (-4.51 to +6.56) points and the actor score by +3.94 (-1.00 to +8.60).

Transformer trained on deployed search positions versus Transformer trained on sampled-prior positions changed the searched score by -2.05 (-5.92 to +1.86) points and the actor score by +0.29 (-2.85 to +3.33).

## Checking the broader joint-action training signal

On 296 positions from 128 reserved training-validation fixtures, picking a command from two independent continuation draws and scoring it on a third changed branch win score by +3.15 points relative to the parent choice. The fitted scorer’s selected actions changed it by -0.45 points. These are branch scores under a heuristic continuation, before on-policy PPO. Epoch selection used these validation rosters.

[Branch validation, intervals and ordered rosters](../sketch5-mb-model-returns/branch-validation.json)

## Which teaching signal reproduced?

Across 322 complete four-command positions, selecting the highest-scoring command on 12 draws and evaluating it on 12 independent draws gained 4.92 branch-win points over the parent’s pick (95% fixture interval 3.31 to 6.60). When testing exact reversals, 4/39 reversed in the same direction on the second draw set. A whole-command ranking offered a more reproducible training target than an exact reversal in this bank. The simulator continued with a heuristic following the actual opponent’s first command.

[Draw allocations and estimates](../sketch5-mb-repeatable-credit/allocation.json) · [Exact opponent mix and protocol deviation](../sketch5-mb-repeatable-credit/sampling.md)

The branch scorer’s centered predictions correlated -0.010 with sampled PPO advantages over 8,192 on-policy decisions. A coefficient fitted on alternate shards changed advantage variance by +0.018%. A useful auxiliary critic would need to predict more of the variation in actual on-policy returns. [Control-variate diagnostic](../sketch5-mb-model-returns/control-variate.json)

## Anticipating the other two commands

On 253 held-back simultaneous requests from 41 training-validation fixtures, four public-state reply heads classified opposing commands with 53.2% to 58.1% accuracy versus 25.3% for per-slot frequencies. The conditionally adjusted pair scorer changed the validation branch-win score by -0.008 points. League qualification on the predeclared rule was False. [Held-back response validation and screening decision](../sketch5-mb-reply-credit/screen-decision.json)

## Testing a wider teacher on training rosters

Eight candidates scored 60.8% and 24 scored 59.4% across 144 matched training games per arm, with eight belief samples and three simulated turns in both. The paired difference was -1.41 points (-6.20 to +3.23). The wider teacher chose outside the initial eight on 53/1173 searched turns. [Full training matchups and teacher comparison](../sketch5-mb-wide-teacher/teacher.json)

## What terminal PPO changed

Over 266 held-out four-command positions, replacing the pretrained command scorer and encoder with their PPO versions while holding the fixture prior fixed changed the heuristic-continuation win score by +0.02 points. The paired interval was -0.07 to +0.09. Over 256 sampled on-policy decisions per seed, the full actor’s first choice changed on 5.5% to 11.7%. Warm-start epoch selection used these validation rosters. [Scorer retention and full-policy changes](../sketch5-mb-context-credit/ppo-retention.json)

## Do training rollouts favor moves that win under deployed play?

From 40 training-roster boards, four joint orders each received six matched terminal games with Carol’s search playing our subsequent turns and the frozen opponent playing throughout (960 finishes). Selecting the order with the best cheap return and measuring it against the original actor choice under deployed play changed win score by +3.19 points (paired 95% interval -2.61 to +9.87). Selecting with three deployed draws and measuring on three independent draws, reversing the split and averaging, changed win score by +3.48 points (-0.49 to +9.10). The within-position correlation between the two estimates was 0.56. Both figures describe branch decisions on training rosters. [Orders, lineups, draws and per-opponent results](../sketch5-mb-continuation-credit/transfer.json)

## Compare with the command search would actually play

The parent’s searched order was among the four training actions on 33/40 boards. Against this deployed reference, selecting among the four orders with three terminal draws and scoring on the other three changed branch win score by +4.36 points (paired interval -0.59 to +10.36). Including the parent’s searched order as an available fallback gave +3.19 points (-1.75 to +9.19). [Matched searched commands and terminal outcomes](../sketch5-mb-search-action-reference/reference.json)

## How much comes from coordination?

Using the same four measured command pairs, an additive estimate averages each slot’s results over both possible partner orders. It then combines the two choices. A joint estimate picks the best complete pair. Both were scored on independent draws. The joint estimate’s gain over the additive estimate was -0.22 points (-0.71 to +0.26) on 322 boards with heuristic continuations and +1.16 points (+0.00 to +3.10) on 40 boards with deployed continuations. The two estimates picked different orders on 10.0% of the deployed draw splits. [Full paired analysis and selection rules](../sketch5-mb-continuation-credit/additive-vs-joint.json)

In one turn-three position with MB149 versus MB99, Mega Floette’s Dazzling Gleam and Basculegion’s Protect went 0/6. Keeping Floette’s command and targeting Corviknight with Last Respects went 6/6. Last Respects also went 6/6 without Mega Evolution. This illustrates an improvement explained by changing one Pokémon’s command. The case was selected after seeing the returns. [All four orders and selection rule](../sketch5-mb-continuation-credit/examples.json)

## Updating the policy directly from matched outcomes

The learner reweights four feasible orders from the same board by their matched win scores, then trains the final actor block and contextual command head with a penalty for deviating from its original policy over all legal orders. The heuristic-return and deployed-return arms share their fixture bank, four draws per order, starting weights, optimizer and compute schedule. [Locked protocol](../sketch5-mb-paired-improvement/protocol.md)
On 48 validation boards the regularized policy improvement with heuristic returns arm changed 0.5 selected orders on average and gained -0.12 deployed-branch win points (paired 95% interval -0.36 to +0.00).
On 48 validation boards the regularized policy improvement with deployed-policy returns arm changed 1.5 selected orders on average and gained -0.25 deployed-branch win points (paired 95% interval -0.62 to +0.00).
The challengers fell short of the prespecified threshold for full-game screening. [Decision and estimates](../sketch5-mb-paired-improvement/screen-decision.json)

Removing the labels’ interaction term while training the otherwise identical transformer changed the validation score by +0.13 points versus learning whole-command returns (paired 95% interval +0.00 to +0.38). [Companion ablation](../sketch5-mb-paired-improvement/additive-decision.json)

## Did the transformer learn the teacher’s corrections?

Across 48 separate validation positions and four seeds, the terminal teacher preferred a different command on 31 seed–position pairs. Whole-command training reproduced 0 of those corrections. The teacher itself chose on two draws and gained +5.17 branch-win points on the other two (paired interval +1.19 to +10.27) versus the starting contextual policy. This distinguishes repeated simulator evidence from the network’s ability to use it on unfamiliar rosters. [Teacher and learner choices](../sketch5-mb-paired-improvement/teacher-opportunity.json)

Giving equal total teaching weight to changed and retained choices within each opponent recovered 0/31 requested corrections. It changed 1.8 of 48 validation choices per seed and moved deployed branch-win score by -0.39 points (-0.84 to +0.00). This follow-up reused the diagnostic validation panel. [Replay-weighted result](../sketch5-mb-credit-replay/decision.json)

On fitting positions, the ordinary update learned 19/33 requested changes and the reweighted update learned 24/33. The exact tabular optimum after including the whole-policy KL still asks for 24 different choices on the validation panel; the ordinary transformer reproduced 0 of them. [Fit versus held-out transfer](../sketch5-mb-credit-replay/fit-recovery.json)

## Does broader coverage help at fixed update count?

The two transformers saw 96 or 288 unique fitting matchups and received exactly 192 optimizer updates. Both used a quarter of positions with repeatable training-rollout improvements and the same 40 new validation matchups.
Joint improvement on 96 distinct matchups recovered 2/20 fresh teacher corrections and changed branch win score by +0.56 points (+0.00 to +1.53).
Joint improvement on 288 distinct matchups recovered 1/20 fresh teacher corrections and changed branch win score by +0.09 points (-0.94 to +1.22).
[Coverage experiment and promotion decision](../sketch5-mb-command-coverage/decision.json)

## Does combining four transformer policies help?

The equal mixture averages the four archived round-2 distributions over legal joint commands. A second challenger learns four mixing weights from public battle features and disagreement between the policies. Its loss uses matched terminal continuations from 384 training positions. Both mixtures use four transformer passes to propose commands, then run the same eight-candidate search as the individual policy.

Median time per searched decision on these runs was 689 ms for the original, 772 ms for the equal mixture and 783 ms for the router. Sketch5 carried concurrent jobs during measurement. [Router training and team pairs](../sketch5-mb-policy-ensemble/training.json)

## Is a stronger joint move already inside the search shortlist?

On 40 saved positions, a diagnostic teacher picked among the parent's actual proposals using three terminal draws and was scored on three independent draws, then the halves were swapped. Reselecting within the original shortlist moved branch win score by +6.29 points (paired 95% interval -0.01 to +13.26). Adding the experimental four orders to that shortlist moved it by another +0.00 points (+0.00 to +0.00).

The original shortlist contained 127/160 orders labeled by the earlier training design. The experiment uses 2,118 matched finishes, including 1,116 additional battles. The teacher sees the simulator only for this training-roster diagnostic. [Orders, draws and exact team pairs](../sketch5-mb-shortlist-audit/results.json)

## Train the final choice among the eight joint moves

A ridge regression learned a correction to the search scores using public move features and the variation in the three-turn forecasts across eight worlds. Training had 384/384 positions with at least two measured commands inside the original shortlist. The scale selected on the first 48 validation positions was 0.25. On the separate 40 matchups, choosing among measured proposals changed 1.5 actions per model and moved branch score by +0.00 points (paired 95% interval +0.00 to +0.00). [Fit, exact fixtures and matched held-out returns](../sketch5-mb-joint-search-value/fit.json)
With all shortlisted moves measured on the 40 original training-roster diagnostic positions, the change versus the actual search choice was -0.07 points (-0.65 to +0.49). [Full-shortlist terminal diagnostic](../sketch5-mb-joint-search-value/diagnostic.json)

## Can the actor learn the effects of a pair of moves?

A shared per-Pokémon encoder scores legal command pairs alongside the original transformer. Both challengers learned from 3,871 fitting positions, including terminal wins with heuristic continuations and with both deployed players continuing the battle. One head also predicted near-term HP and survivor margins and learned how the payoff of changing one ally’s command depends on its partner’s choice. The original transformer and search leaf stayed frozen.
This stage used fitted action values on saved positions. The shared encoder maps 41 features per ally through 64 and 48 hidden units. The joint head takes the sum and elementwise product of both embeddings plus 38 joint features, then passes them through 96 and 64 hidden units. The two training arms used identical fixture bootstraps and optimizer schedules. The tactical arm changes two auxiliary targets together, so the comparison measures their combined effect.

Of 291 positions selected for a possible reversal, 81 repeated a reversal in the same direction on independent draws under heuristic continuations. Each board received 24 fresh draws per order. The separate 40-position test uses deployed continuations.
The shared command head trained on terminal returns changed 18.5 of 40 actions per seed and moved branch win score by -1.60 points (paired 95% interval -5.09 to +1.88). On validated partner reversals it got both rankings right in 1/12 held-out slot cases, versus 0 for the original policy.
The shared command head trained on terminal returns and tactical effects changed 13.0 of 40 actions per seed and moved branch win score by -1.53 points (paired 95% interval -3.95 to +1.17). On validated partner reversals it got both rankings right in 0/12 held-out slot cases, versus 0 for the original policy.
[Training protocol](../sketch5-mb-tactical-effects/protocol.md) · [Paired branch and full-game checks](../sketch5-mb-tactical-effects/verified.json)
Of the 12 held-out slot cases that repeated on the pooled fresh draws, 3 repeated in each independent half. [Selected game examples, move targets and draw outcomes](../sketch5-mb-tactical-effects/examples.json)
On unseen rosters the tactical head correctly ranked 65.3% of strict comparisons for the immediate margin, 58.1% for the three-turn margin, and 53.6% for terminal wins with deployed continuations. These figures average within a position, then over positions with an observed difference and four fitted models. Margins were measured on 563 positions and deployed terminal returns on 88. [Prediction accuracy by target and seed](../sketch5-mb-tactical-effects/prediction.json)
On the separate 40-matchup panel, two deployed draws ranked orders correctly on 62.1% of strict comparisons against the other two draws. The tactical head scored 52.9% on those same comparisons. The paired difference was +9.23 points (-0.94 to +19.58). 28 positions supplied a strict comparison. [Independent draw comparison](../sketch5-mb-tactical-effects/label-noise.json)

## Compare both training objectives at the same policy update size

Both heads use identical original checkpoints in this follow-up. The first comparison applies the same multiplier of 28. The second comparison limits each update to 0.05 nats of KL divergence from the parent's distribution over all legal orders, with at most 2 units of change in any pairwise log odds. This keeps the same search budget. It is an exploratory follow-up to the independently tuned arms.

| Head and rule | Mean KL on 88 boards | Greedy commands changed across 352 seed–position pairs |
|---|---:|---:|
| Shared command head trained on terminal returns (tuned) | 3.003 | 230 |
| Shared command head trained on terminal returns (same28) | 1.408 | 190 |
| Shared command head trained on terminal returns (bounded) | 0.023 | 28 |
| Shared command head trained on terminal returns and tactical effects (tuned) | 1.363 | 187 |
| Shared command head trained on terminal returns and tactical effects (same28) | 1.363 | 187 |
| Shared command head trained on terminal returns and tactical effects (bounded) | 0.027 | 25 |

[Trust limits, exact positions and measured distributions](../sketch5-mb-joint-policy-trust/trust.json)

## Does the deployed actor reach the positions used for training?

From the same preview, simulator seed and seat on all 472 labeled fixtures, the deployed parent reached the exact saved observation on 70 and fielded the same four active Pokémon in the same slots on 161. In 9 fixtures the deployed battle had already ended by that decision number. Across 1,888 labeled orders, 608 could be issued with the same four active Pokémon. The original trajectories sampled the parent’s action prior at temperature 1.5. Their subsequent forced branches used actual deployed players. This comparison measures the difference in positions visited before the intervention. [Exact paired visits, commands and lineups](../sketch5-mb-joint-state-coverage/visits.json)

## Can terminal rollouts teach joint decisions along deployed trajectories?

The same 40 training fixtures and six matched draws were used on two paths from native preview. One path sampled the archived action prior and one used Carol’s actual search. At each root the diagnostic teacher chose among four existing proposals, with the original searched action first. A complete two-by-two set anchored on that action was available on 21/40 searched trajectories and 24/40 sampled trajectories. The new path required 960 full terminal battles.
Searched trajectories gave +9.10 points (paired 95% interval +3.68 to +15.29).
Sampled trajectories gave +2.81 points (paired 95% interval -3.20 to +9.68).
Paired difference gave +6.29 points (paired 95% interval -2.62 to +15.10).
[Exact positions, four orders, lineups and terminal outcomes](../sketch5-mb-on-policy-joint-probe/comparison.json)

## Does a student recover that opportunity on different rosters?

For each of the 40 searched test positions, two students were fitted on the same other fixtures after excluding every game containing either tested tournament roster. One learned from sampled positions and the other from positions reached by deployed search. The four bootstraps, original eight-command search features and 0.25 update multiplier were matched. Both students chose from the same four measured orders at the searched test position.
Sampled-position student changed held-out branch win score by -0.97 points (paired 95% interval -4.64 to +2.71).
Deployed-position student changed held-out branch win score by +0.34 points (paired 95% interval -2.51 to +3.24).
Deployed minus sampled changed held-out branch win score by +1.31 points (paired 95% interval -0.72 to +3.82).
[Fixture exclusions, student decisions and paired outcomes](../sketch5-mb-joint-root-transfer/transfer.json)

## Fine-tune the transformer where the search policy actually plays

Both arms use the same 192 fitting fixtures, 40 roster-disjoint validation fixtures, four terminal draws per candidate and 16 epochs. They fine-tune the final actor transformer block and a joint-command head. In direct play it uses allied Pokémon, their moves and targets. In search it also uses forecasts from the same eight proposals, eight worlds and three turns. Each update is limited to 0.05 nats and 2 units of pairwise log odds. In total 14,848 outcome entries used 10,800 new terminal simulations, 2,352 previously measured labels and 1,696 duplicates on identical trajectories.
On positions reached by deployed search, branch win score changed by -0.02 points for the sampled-position transformer and +1.12 for the deployed-position transformer. Their paired difference was +1.14 points (-3.20 to +5.47).
On positions reached by sampling, branch win score changed by -2.47 points for the sampled-position transformer and -2.60 for the deployed-position transformer. Their paired difference was -0.14 points (-2.95 to +2.58).
[Locked procedure](../sketch5-mb-visited-transformer/protocol.md) · [Verified full games and paired branch results](../sketch5-mb-visited-transformer/verified.json)

On 27/40 held-out searched boards the shortlist contained all four combinations of two moves per ally. Selecting from all eight commands using two terminal draws and scoring on the other two gained +8.61 branch-win points versus the parent (+2.04 to +16.18). Compared with first fitting separate, additive move scores for each ally on the same two draws, the unrestricted joint ranking gained -1.79 points (-3.47 to -0.35). All six splits contribute equally, with uncertainty over matchup positions.
[Cross-draw teacher decisions](../sketch5-mb-visited-transformer/teacher.json) · [Additive and joint choices](../sketch5-mb-visited-transformer/interaction-transfer.json)

## What does a learned interaction between allies add?

Both variants use the same earlier contextual move embeddings and the same correction expressible as one score per ally. The second model also fits the part of measured advantage that requires knowing both commands together. This part is identifiable only when the shortlist contains a cycle of command combinations. Both share the same maximum update and scale at every decision.
Across the same 40 held-out positions reached by deployed search, separate ally scores changed branch win score by +0.94 points versus Carol. Including the learned interaction changed it by +0.55 points versus Carol. The paired effect of the interaction was -0.39 points (-3.17 to +2.71). Neither met the prespecified branch threshold for full games.
[Matched additive and joint predictions, fixtures and criterion](../sketch5-mb-separated-joint-credit/validation.json)

## Train on the pooled per-ally return estimate

On the same 192 deployed-play fitting matchups, a third copy of the transformer used the per-position additive estimates of terminal return as its teaching targets. All eight raw outcomes per decision remained available for evaluation. The training architecture, seeds, epochs, optimizer order and deployment bounds match the original joint-return transformer.
Changing only those fitting labels moved the full-game searched score by +2.67 (-0.83 to +6.88) points relative to the unpooled model. [Paired label ablation](../sketch5-mb-marginal-teacher/verified.json)

## Restrict the transformer to the decisions it trained on

The training bank included only decisions with a usable search shortlist. The original deployment also used the learner when forecasting was unavailable. With the learned shortlist policy fixed, turning on its fallback moves changed the score by -0.35 (-0.94 to +0.00) points. [Complete deployment ablation](../sketch5-mb-joint-fallback/verified.json)

## Can offline RL identify better joint moves in logged full games?

Both learners started with the same frozen transformer tokens and trained on 38,030 logged search choices across 6,059 fitting games or partial games, partitioned by checkpoint seed. The critic used 45,874 observed transitions, terminal win/draw/loss and no intermediate reward. The imitation control gave all selected moves equal weight within opponent. IQL used a twin action critic, a 0.7-expectile state value and advantage-weighted imitation. Both changed only the choice among the searched proposals.
The IQL policy changed the full-game score by +0.65 (-1.56 to +2.68) percentage points relative to uniform imitation. The standalone actor and native preview remained Carol’s in both deployments.
[Full-game checks and opponent breakdown](../sketch5-mb-joint-iql/verified.json) · [Offline training protocol](../sketch5-mb-joint-iql/protocol.md)
On 40 separate boards entered through search, the critic ranked 54.2% of 509 move pairs in the order of their measured terminal wins. Directly picking its highest value changed branch win score by -0.02 points (-7.12 to +7.25) versus the original search. Each candidate had four terminal draws. [Measured alternatives](../sketch5-mb-joint-iql/branch-validation.json)

## Learn the opposing move pair used by search

Both challengers keep the contextual actor and learn how opponents answer its joint orders. The second uses matched terminal continuations to choose which response forecast enters the fixed-budget search. Each scores the original 640 full games. [Prediction accuracy, win rates, and exact team matrix](../sketch5-mb-contextual-reply-learning/README.md)

The paired conditional-response test isolates the contribution of keeping the two simulated opposing moves statistically dependent. [Joint and marginal distributions on the same games](../sketch5-mb-joint-response/README.md)

The contextual reply learner uses the existing transformer forward pass to score each opposing move and its response to the partner’s choice. [Additive and joint transformer heads](../sketch5-mb-transformer-reply/README.md)

On separate training-validation rosters, revealing the opponent’s already-committed joint order to six hypothetical worlds changed the full-game score by +16.40 points. This advance-information diagnostic uses 128 full games per condition. [Protocol, exact teams and paired outcomes](../sketch5-mb-reply-information/README.md)

We also trained our own allied joint policy directly on six matched terminal outcomes per command at real disagreements. [Counterfactual policy gradient and partner-interaction ablation](../sketch5-mb-own-joint-improvement/README.md)

The response-selection study changes how the planner draws its six model-based replies. [Modal, stratified and ordinary samples from the same model](../sketch5-mb-reply-selection/README.md)

Episodic policy optimization tuned the strengths of the allied-command head and the opposing response model using full-game wins. [Four-way factorial on roster-disjoint matchups](../sketch5-mb-joint-policy-calibration/README.md)

We trained the public actor on every scored joint command from a training-only planner that could observe the opposing move. [Privileged teacher and public students](../sketch5-mb-privileged-joint-teacher/README.md)

A separate factorial compares learned and heuristic opposing moves in turns two and three of the simulated search. [Matched sampling and opponent-policy ablation](../sketch5-mb-joint-continuations/README.md)

## Connections to related RL experiments

Foerster and colleagues studied cooperative StarCraft control by varying one agent’s action while holding its partners’ actions fixed. Our two- and four-command designs use that credit-assignment idea with matched Pokémon simulator outcomes. In our setting a single actor observes both allied slots and can issue their joint order. [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926)
VGC-Bench compared BC-initialized self-play, fictitious play and double oracle across team counts. Their generalization test favored training on more teams, while specialists were stronger on familiar matchups. Our expanded runs reserve complete tournament rosters and evaluate on reciprocal full games. [VGC-Bench experiments](https://github.com/cameronangliss/vgc-bench)

[Exact training and evaluation team matrix](team-matrices.json) · [Frozen league](../sketch5-mb-benchmark-league/README.md) · [Feedback protocol](../sketch5-mb-rectangle-ppo/protocol.md)
