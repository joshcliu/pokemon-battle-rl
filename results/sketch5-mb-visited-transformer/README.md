# Learning the two allies’ commands together

A joint move specifies both active Pokémon’s commands and targets. All league scores below are full games from native team preview against five frozen opponents. A win scores one point and a draw scores half a point. Each policy uses the same 16 reciprocal matchups, checkpoint seeds 2–5 and 640 battle fixtures.

| Policy | Weighted win score | Gains over Carol in points, paired 95% interval |
|---|---:|---:|
| Carol’s round 2 with search | 58.88% | Reference |
| Earlier contextual joint scorer | 59.95% | +1.07 (-0.79 to +3.02) |
| Transformer trained on sampled positions | 55.45% | -3.43 (-7.92 to +1.32) |
| Transformer trained on deployed positions | 53.40% | -5.48 (-10.96 to +0.07) |
| Uniform imitation of logged searched moves | 57.85% | -1.04 (-4.21 to +2.00) |
| Implicit Q-learning | 58.50% | -0.38 (-3.63 to +3.12) |
| Same deployed-position transformer trained on pooled ally labels | 56.07% | -2.81 (-7.49 to +1.78) |
| Learned reranking with Carol on fallback decisions | 53.74% | -5.14 (-10.42 to +0.26) |
| Carol’s ranking with learned fallback decisions | 58.79% | -0.09 (-0.27 to +0.00) |

All newly screened candidates scored below the 70% threshold for independent confirmation. The 16 final-reserve teams remain sealed.

The strongest screened policy in this comparison scored 79.17% against the three lighter-weight opponents and 49.61% against the two archived search champions. Keeping its first score fixed, a 70% league score would require 65.06% against the two champions. They account for 65% of the total.

## What I would train next

Keep one policy responsible for the complete pair. Use all four combinations when collecting an example of coordination so we can separate a generally strong move from a partner-dependent reversal. With only two finishes per candidate, pooling evidence across partner choices helped the simulator teacher. Applying that pooling to the fitting targets changed the transformer's full-game score by +2.67 (-0.83 to +6.88) points.

Allocate fresh continuations to positions where the two halves of the move comparison disagree, and test the resulting rule on untouched teams. In this study 1 of 27 rectangles showed a partner reversal that repeated on two independent sets of eight draws. Compare an interaction-enabled learner with the same learner using separate move values, matching the total number of simulator turns and evaluating all five opponents from preview. Keep an unbiased held-out position sample when oversampling rare tactical situations.

## Does training on the boards the bot visits help?

The final actor transformer block and a joint move head trained for 16 epochs on 192 matchups. One copy learned on boards reached by sampling Carol’s move prior. The other learned on boards reached by Carol’s deployed search. Each board supplied eight joint orders and four terminal returns per order. Training and validation contributed 14,848 labeled entries from 10,800 new battles, 2,352 archived outcomes and 1,696 outcomes shared on identical boards.

On 40 roster-disjoint boards reached by search, the deployed-position student minus the sampled-position student changed branch win score by +1.14 (-3.20 to +5.47) points. In the 640 full games the corresponding difference was -2.05 (-5.92 to +1.86) points. The standalone actor scores were 41.26% and 41.54%, respectively.

The deployed-position transformer gained +9.26 branch-win points on its own fitting positions and +1.12 (-4.77 to +6.79) points on held-out positions. It changed Carol’s move on 48.62% of held-out decisions. The fitting result reuses the outcomes used to train the network.

[Training protocol](protocol.md) · [Verified scores and intervals](verified.json)

## Do errors come from ranking joint moves or from fallback decisions?

The deployed-position transformer trained only on boards with eight forecasted moves. During play it also chose replacements and other unforecastable moves. Against the same frozen league, turning on learned reranking alone scored 53.74%. Turning on learned fallbacks alone scored 58.79%. Adding the fallback overrides when reranking was already on changed the score by -0.35 (-0.94 to +0.00) points.

We traced 40 games chosen without looking at their outcomes and reproduced all original scores and turn counts. The challenger changed 91/248 searched decisions and 0/64 fallback decisions along Carol’s trajectories.

[Four deployment cells](../sketch5-mb-joint-fallback/verified.json) · [Move-by-move replay](../sketch5-mb-joint-fallback/trace.json)

## Do we need the interaction between the two moves?

The search offered a complete two-by-two rectangle on 27/40 boards, giving 72 such rectangles. A teacher chose using two terminal draws and scored on two different draws. Its gain over Carol’s search was +8.61 (+2.04 to +16.18) branch-win points. Its gain over separately scoring the two allies’ commands on the same draws was -1.79 (-3.47 to -0.35) points.

The fitted control learned the part of the outcome correction expressible as a separate score for each ally. A second term learned the residual that depends on their combination. Adding that term changed branch win score by -0.39 (-3.17 to +2.71) points. Both variants fell below the prespecified rule for advancing to full games.

A strict partner-dependent reversal in the same direction on both preassigned draw halves occurred on 0/40 boards, across 0 ally–rectangle combinations.

For example, on MB190 versus MB29 on turn 4, basculegion and ninetalesalola played `move wavecrash 1, move freezedry 1` for 0/4 wins. Changing their order to `move lastrespects 1, move blizzard` gave 4/4 on the same draws. This illustrates an improved pair. Establishing a partner interaction requires comparing the two crossed orders too.

We then replayed one rectangle per eligible board with **16 additional independent finishes per move**, or 1,728 games. Of 8 strict reversals on the first eight draws, 2 repeated on the other eight, across 1/27 boards. With eight draws to choose and eight to score, the unrestricted joint teacher minus the additive teacher was -0.34 (-2.41 to +2.22) branch-win points. This panel covers positions whose public search shortlist contained a complete rectangle.

[Fresh outcomes and repeated reversals](../sketch5-mb-repeat-joint-rectangles/verified.json)

On turn 4 of MB462 versus MB165, sneasler and sinistcha faced mawile and kingambit. The first and second groups use separate continuation seeds.

| Joint move | Wins on first eight | Wins on second eight |
|---|---:|---:|
| `move closecombat 2, move matchagotcha` | 2/8 | 1/8 |
| `move closecombat 2, move ragepowder` | 8/8 | 8/8 |
| `move fakeout 2, move matchagotcha` | 8/8 | 8/8 |
| `move fakeout 2, move ragepowder` | 6/8 | 6/8 |

[Joint and additive teacher results](interaction-transfer.json) · [Paired examples](examples.json) · [Learned interaction control](../sketch5-mb-separated-joint-credit/validation.json)

## Does pooling the terminal labels improve the transformer?

The follow-up changed only the fitting targets on the same 192 deployed-play boards. It pooled each command’s outcomes across partner choices while preserving the joint transformer architecture, initialization, optimizer and search budget. On the 40 diagnostic boards, pooling changed branch score by -0.62 (-2.57 to +1.24) points. In full games, pooling changed the searched score by +2.67 (-0.83 to +6.88) points relative to training on the raw pair outcomes. The same diagnostic boards motivated this follow-up.

[Matched transformer ablation](../sketch5-mb-marginal-teacher/verified.json)

## What did offline RL learn from whole games?

The offline critic learned from 45,874 within-game transitions. Its two action-value heads learned terminal win/draw/loss with discount 0.99. A 0.7-expectile state value supplied the baseline. Both actor heads trained on the same 38,030 logged joint moves and used Carol’s frozen transformer tokens. IQL weighted moves by estimated advantage. The control imitated them uniformly within opponent.

Advantage weighting changed the full-game league score by +0.65 (-1.56 to +2.68) points versus uniform imitation. Given alternative moves on the 40 held-out boards, the critic ranked 54.22% of 509 strictly ordered measured pairs correctly. Picking its largest predicted return changed branch win score by -0.02 (-7.12 to +7.25) points versus the searched parent.

[Offline data and protocol](../sketch5-mb-joint-iql/protocol.md) · [Verified game scores](../sketch5-mb-joint-iql/verified.json) · [Held-out critic predictions](../sketch5-mb-joint-iql/branch-validation.json)

## Does the same public board support different moves?

On 20 held-out opening positions the opponent brought the same leads and two different bench Pokémon. Our input, legal orders, search scores and four available moves matched across both worlds. In 640 matched finishes, selecting using two draws from the correct hidden bench versus the other bench changed the branch-win score by +4.11 (-0.54 to +8.94) points. Selecting using two draws from the true bench versus one from each possible bench changed it by +0.80 (-1.21 to +3.02) points. Both comparisons score on separate draws. This intervention measures sensitivity to a deliberately changed reserve pair.

[Exact worlds, orders and terminal results](../sketch5-mb-hidden-bench-credit/results.json) · [Hidden reserve protocol](../sketch5-mb-hidden-bench-credit/protocol.md)

## Teams and opponents

Each pair played in both directions against released BC, independent PPO, greedy round 2, the heuristic-search champion and the BC-reply champion. Their weights were 11.67%, 11.67%, 11.67%, 32.50% and 32.50%. All candidates started at native BC preview and used eight candidates, eight simulated worlds and three forecast turns.

MB449/MB125, MB124/MB220, MB228/MB52, MB194/MB514, MB541/MB423, MB183/MB316, MB432/MB504, MB385/MB15, MB23/MB299, MB2/MB550, MB264/MB249, MB369/MB39, MB289/MB242, MB464/MB573, MB204/MB439, MB458/MB168.

[Every training matchup, seed, seat and lineup](../sketch5-mb-seventy/team-matrices.json) · [Complete league report](../sketch5-mb-seventy/README.md)
