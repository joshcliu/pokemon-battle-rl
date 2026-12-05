# Joint training for shortlist proposals and battle moves

## Training on the first actual disagreement

Ordinary search scored 66.67% on 256 fresh full games. The original ungated challenger scored 67.27%. Selective heads trained on the first disagreement scored 67.03%, versus 65.45% for sampling a random disagreement in the same game. The paired first-minus-random effect was +1.58 [-0.81, +4.06] percentage points.

Of 1,024 training games, 374 had a differing submitted move. The samplers selected different turns in 40 games. Each sampler received 4,488 terminal continuations. With the first-trained pair fixed, enabling just the proposer scored 67.44% and enabling just the chooser scored 66.26%. The full-game interaction was -0.00 [-0.00, -0.00] points.

[First versus random and opponent breakdown](../sketch5-mb-first-disagreement/README.md) · [Full-game head ablation and blind branch values](../sketch5-mb-first-disagreement/components.md) · [Exact rosters, seats and native fours](../sketch5-mb-first-disagreement/teams.md)

## Does credit need to flow both ways?

With both learned heads enabled in battle, independent fitting scored 65.85%, downstream credit alone 67.03%, proposer reach weighting alone 65.85%, and training with both signals 67.03%. The paired two-way-minus-independent effect was +1.18 [+0.00, +2.72] points. The factorial interaction was -0.00 [-0.00, -0.00] points. The registered decision was **no candidate advanced**. [Training comparison and exact fixtures](../sketch5-mb-first-joint-credit/README.md)

The two-way and independently trained pairs played different transcripts on 8 of 256 fixtures. Among these, the two-way pair improved 3 final outcomes and worsened 0. [Native replay interventions](../sketch5-mb-first-joint-credit/replays.md)

## What moves could the chooser actually learn?

Only 8 of 374 first disagreements gave the two heads three or more distinct orders through their four override paths. On 64 fitting-roster disagreements, choosing with two native outcomes per action and testing on a third gave +3.57 [-0.65, +8.22] points over the original move with the narrow routes, +4.82 [-0.49, +10.61] with all orders in the incumbent menu, and +5.90 [+0.54, +11.64] with all orders in both menus. These are scores after a single intervention with outcome information. [Complete-menu diagnostic and paired uncertainty](../sketch5-mb-eight-order-opportunity/README.md)

## Can the public policy learn to choose from all eight orders?

On 256 full games ordinary search scored 66.67%. Giving the chooser every order on the original menu scored 64.06%. Learning both heads independently scored 63.57%, and giving the proposer credit for what the chooser actually submitted scored 62.89%. The paired joint-minus-independent difference was -0.69 [-2.68, +1.34] points. Downstream feedback changed 7 of 55 training targets. [All-order training, roster-excluded estimates and full-game intervals](../sketch5-mb-full-menu-credit/README.md)

The four frozen PPO actors used the same eight-command, eight-world, three-turn search and native BC team preview. The first table compares all nine players on the same 256 full games per policy, covering 128 reciprocal team pairs. Later experiments use separate panels. The opponent mixture weighs the two search champions at 32.5% each.

| Policy | Full-game score | Paired change vs ordinary search, points [95%] |
|---|---:|---:|
| Ordinary searched PPO | 65.45% | Reference |
| Public, archived boards | 65.49% | +0.04 [-1.05, +1.22] |
| Transformer, archived boards | 64.35% | -1.09 [-4.67, +2.48] |
| Public, expanded data | 63.09% | -2.35 [-4.39, -0.36] |
| Transformer, expanded data | 65.85% | +0.41 [-2.68, +3.25] |
| Independent heads | 64.03% | -1.42 [-6.36, +3.66] |
| Credit to proposer | 64.35% | -1.09 [-5.68, +3.49] |
| Feedback to chooser | 64.80% | -0.65 [-5.72, +4.51] |
| Both directions | 65.12% | -0.32 [-5.27, +4.67] |

## Did the heads help each other?

On 50 of 80 held positions, all three shortlists led ordinary search to the same physical order. On those turns the proposer can receive a different return only if the final chooser uses another move. The two trained players actually submitted different orders on 8 of the 80 held positions.

The fully coupled policy scored 65.12% versus 64.03% for independent training. The paired difference was **+1.09 [-2.48, +4.63] points**. The difference-in-differences interaction between passing executed-move credit to the proposer and passing shortlist frequencies to the chooser was +0.00 [-1.62, +1.62] points.

The first chooser changed 62 of 384 fitting-menu choices. This changed the proposer's measured terminal target on 17 menus. The independent and coupled proposals subsequently disagreed on 16 of 128 fitting boards. These intermediate counts measure whether useful information can travel between the two decisions.

The fixed-proposer experiment isolates the move critic. On the expanded fitting bank, adding transformer action features changed the full-game score by +2.76 [-0.73, +6.05] points relative to public mechanics and planner scores. On 80 separate held games the contextual critic changed single-turn terminal score by +0.77 [+0.00, +1.93] points versus ordinary search.

With access to three native endings per candidate and scoring on three independent endings, changing only the shortlist yielded +0.69 [-0.68, +2.38] points, changing the final move on the incumbent shortlist yielded +2.20 [-0.31, +5.11], and changing both yielded +3.47 [+0.55, +6.75]. These are full-match outcomes after one intervention and incumbent continuation. They describe the information available in the training target.

## Official promotion decisions

- **Fixed proposer.** No candidate met the promotion criteria.
- **Staged joint training.** No candidate met the promotion criteria.

[Fixed-proposer study](../sketch5-mb-contextual-move-critic/README.md) · [Staged joint training](../sketch5-mb-staged-joint-credit/README.md) · [Which decisions can gain terminal score?](../sketch5-mb-staged-joint-credit/opportunity.md) · [Matched battle replays](../sketch5-mb-staged-joint-credit/first-changes.md) · [Exact team pairs, seeds, seats and native fours](../sketch5-mb-staged-joint-credit/teams.md)

## Does a cheaper, denser training signal help?

On 64 separate training-roster positions, using native next-turn HP, knockouts and immediate finishes as a control variate changed held squared error from 0.14594 to 0.14423. The gain on unused terminal draws from the chosen move changed by -0.66 [-2.69, +1.20] points. The target remained the probability of winning the game. [Label estimator and paired comparison](../sketch5-mb-joint-credit-variance/README.md)

## Does joint PPO improve when the same move receives one probability?

On a separate 256-game panel, ordinary search scored 71.78%, joint PPO clipped separately on each decision path scored 69.83%, and applying the clip to the probability of the actual submitted move scored 67.40%. The paired physical-minus-route difference was -2.44 [-5.32, +0.41] points. Both methods trained the same two residual heads on the same 512 boards. The four underlying transformer checkpoints stayed frozen.

The registered decision was **no candidate advanced**. [Distinct-action PPO training and intervals](../sketch5-mb-physical-joint-ppo/README.md) · [Exact team matrix for this panel](../sketch5-mb-physical-joint-ppo/teams.md)

In a post-result test on those same fixtures, enabling only the learned proposer scored 68.57%, and enabling only the learned chooser scored 70.60%. Changing just the first differing order and handing the remaining game to ordinary search scored 67.35%. All 91 changed native input logs were independently replayed. On 50 fixtures the first change occurred by turn two. Changing that order alone improved 3 results and worsened 12. [Component effects and first-move interventions](../sketch5-mb-physical-joint-ppo/components.md)

## Does protecting the opening transfer to fresh team pairs?

Ordinary search scored 67.03% on a third, distinct 256-game panel. The existing jointly trained policy scored 67.40% throughout the match and 65.00% when enabled after turn two. Training only on later decisions and deploying there scored 66.22%. Relative to ordinary search, the late-trained player's paired effect was -0.81 [-2.44, +0.41] points.

The registered decision was **no candidate advanced**. [Late-phase training and matched controls](../sketch5-mb-late-joint-ppo/README.md) · [Exact fresh team pairs and both fours](../sketch5-mb-late-joint-ppo/teams.md)

## What to train on next

Across the two fresh panels the same ordinary player scored 69.41% and the same physical-order PPO player scored 67.40%. Their paired difference was -2.01 [-4.34, +0.32] points on 512 games. Replacing only the first differing move scored 67.96%, a +0.57 [-0.22, +1.38]-point change from using the learned policy for the entire game. This post-result replay analysis used 182 independently reproduced changed transcripts.

Prioritize the first decision at which a learner in a full game from preview would submit a different pair of moves. On new training rosters, branch both orders with matched simulator and opponent randomness, then return control to the same frozen continuation. Keep every scheduled game in the denominator. Compare training on the first disagreement with a uniformly sampled disagreement from the same games and the same terminal simulation budget. Track whether predicted improvements survive new rosters and complete games before giving the proposer more influence.

[Pooled estimates, independent replay panel and uncertainty](../sketch5-mb-late-joint-ppo/pooled-replays.md)
