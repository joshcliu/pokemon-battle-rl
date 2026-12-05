# Training the joint move proposer and final selector

Keep the incumbent PPO proposer with search making the final choice. Joint and separate fitting produced nearly identical proposer scores on a fresh set of team pairs. The expanded move set contains useful alternatives, but our fitted chooser rarely identifies them from the public features.

For the next joint-training comparison, freeze the proposer and fit an action-conditioned critic on the transformer's public battle-state representation. Give it two legal move pairs from the same board and train it to predict their difference in terminal win score using matched native continuations. First test its selected moves on new team pairings and independent continuation draws. If it can identify profitable switches from search, compare alternating proposer/chooser updates with simultaneous updates under the same simulator budget.

The incumbent with a jointly trained proposer scored **70.59%** on the frozen 640 development games and **66.03%** on the shifted 1,280. The separately trained proposer scored 66.20% on the shifted games. The project's 70% criterion applies to both panels.

## Did the proposer gain replicate?

On a third set of 256 games with every unordered pairing excluded from the two earlier panels, the separately trained proposer with fixed search scored **62.85%** versus **62.41%** for the incumbent and **62.81%** for the jointly fitted proposer. Separate training changed score by +0.45 [-2.96, +3.90] points relative to the incumbent and +0.04 [-1.99, +2.07] points relative to joint fitting. This prospective replication did not qualify the separate proposer.

[Prospective replication and confidence intervals](../sketch5-mb-expanded-proposer-replication/README.md) · [Exact pairs and native fours](../sketch5-mb-expanded-proposer-replication/teams.md)

## A public policy trained on the expanded move set

We then fitted both heads on 128 other positions using 2,240 native terminal outcomes. On a different 256 full-game fixtures, the original scored 72.47%, the separate heads 74.95%, and both joint heads 73.00%. Joint versus separate training changed score by **-1.95 [-4.67, +0.49] points**. The joint chooser replaced search’s move on 16 of 1646 turns with an alternative.

The locked promotion decision was **expandedseparateheads**.

The verified screen score was 68.33% on 640 games.

On the 80 pilot boards excluded from fitting, applying the learned joint chooser to the same fixed shortlist changed the measured terminal gain by +0.00 [+0.00, +0.00] points under greedy continuation. [Public versus outcome-assisted move choices](../sketch5-mb-expanded-joint-selector/public-transfer.md)

[Public joint training, component controls and opponent results](../sketch5-mb-expanded-joint-selector/README.md) · [Exact full-game teams and lineups](../sketch5-mb-expanded-joint-selector/teams.md)

Three validation fixtures included a turn where search returned a legal fallback without a scored list. The selector retained that move. All 20 replayed control transcripts matched before completing the 9 affected policy–fixture combinations. [Registered and executed sources](../sketch5-mb-expanded-joint-selector/fallback-repair.json)

On that same selection panel the separate proposer scored 75.76% with fixed search. Giving its separate chooser final authority changed score by -0.81 [-2.03, +0.00] points. These component controls were scheduled after nomination. [Matched deployment factorial](../sketch5-mb-expanded-separate-components/README.md)

A separate public critic regressed directly on the matched terminal advantage of each move. Its greedy choice changed single-turn gain by -1.76 [-6.38, +1.22] points on the same 80 pilot boards. [Paired advantage regression and uncertainty control](../sketch5-mb-expanded-advantage/README.md)

We matched all 256 full-game fixtures across four studies. The original PPO proposer and search scored 66.83% on this selection panel. The two halves used different roster pairings. Reusing the same fixtures across studies makes their results correlated. [Exact team matrix, both opening fours and simulation seeds](../sketch5-mb-rollout-precision/teams.md)

| Policy | First 128 | Second 128 | Pooled | Change from original, points [paired 95%] |
|---|---:|---:|---:|---:|
| Original PPO proposer and search | 64.35% | 69.31% | 66.83% | Reference |
| 256 boards, 3 draws per move | 62.00% | 66.79% | 64.40% | -2.44 [-5.60, +0.73] |
| 64 boards, 3 draws per move | 63.63% | 68.25% | 65.94% | -0.90 [-4.83, +3.04] |
| 64 boards, 12 draws per move | 63.54% | 66.62% | 65.08% | -1.75 [-5.41, +1.91] |
| 12 draws, final choice left to search | 63.54% | 66.62% | 65.08% | -1.75 [-5.41, +1.91] |
| 256 boards, shared heads | 63.54% | 66.88% | 65.21% | -1.63 [-4.39, +1.14] |
| 64 boards, shared heads | 62.65% | 68.50% | 65.57% | -1.26 [-4.51, +1.99] |
| 256 boards, shared heads plus residuals | 62.73% | 64.52% | 63.62% | -3.21 [-6.05, -0.41] |
| Two learned stat profiles | 68.73% | 66.06% | 67.40% | +0.56 [-4.27, +5.31] |
| Four learned stat profiles | 69.71% | 64.60% | 67.16% | +0.32 [-5.89, +6.42] |
| Learned stats in simulation only | 70.35% | 63.79% | 67.07% | +0.24 [-5.74, +6.21] |
| Learned stats in reply model only | 65.00% | 71.75% | 68.38% | +1.54 [-0.41, +3.57] |

![Paired full-game win-score effects](rollout-precision-effects.png)

## What the two heads actually changed

The proposer chooses which two joint commands can enter the eight search slots. The final selector sees a comparison between the ordinary search decision and a permitted alternative. Both heads maximize expected terminal score under their joint distribution, with a penalty for moving far from their initial policies. These trials updated the decision heads above frozen PPO backbones.

| Policy | Changed shortlist / offers | Final overrides / eligible turns |
|---|---:|---:|
| 256 boards, 3 draws per move | 238 / 1674 | 8 / 528 |
| 64 boards, 3 draws per move | 440 / 1662 | 5 / 526 |
| 64 boards, 12 draws per move | 360 / 1643 | 0 / 519 |
| 256 boards, shared heads | 89 / 1687 | 4 / 566 |
| 64 boards, shared heads | 342 / 1636 | 0 / 543 |
| 256 boards, shared heads plus residuals | 167 / 1678 | 6 / 543 |

The equal-budget arms each used exactly 2,175 native terminal continuations. The 64-board precise head changed 0 full battle transcripts relative to the same proposer followed by fixed search. Among the 64 fitting positions, 35 had a distinct permitted alternative under the fitted shortlist. Six fresh endings gave that alternative a higher empirical return on 1 boards and a lower one on 6. Forcing every available switch changed estimated win score by -1.57 [-3.11, -0.27] points. These are independent draws on fitting positions. [Budget experiment](../sketch5-mb-rollout-precision/README.md) · [Per-board chooser audit](../sketch5-mb-rollout-precision/selector-opportunities.json)

At fixed wide labels, sharing the joint heads across the four pretrained backbones changed full-game score by +0.81 [-2.80, +4.43] points. At fixed precise labels the change was +0.49 [-3.36, +4.23]. The head trained on three backbones and applied to the fourth changed the estimated single-move gain on 80 held positions by -0.73 [-3.49, +1.84] points relative to a per-seed head. Each pooled treatment is a single fit across the four seeds. [Pooling and transfer results](../sketch5-mb-shared-rollout-credit/README.md)

## Which alternatives are worth teaching?

Across 80 held training matchups, letting a hypothetical chooser consider the PPO favorite and forecast runner-up from all eight already searched moves changed the independently measured opportunity by +5.69 [+1.72, +10.87] points versus the narrow selector. The rule uses three native outcomes to choose and three disjoint outcomes to score, averaged over all splits. It cannot run as a public match policy. The locked training-data collection criterion was **met**. [Counterfactuals and exact teams](../sketch5-mb-selector-menu/README.md)

## Hidden information in search

Learning opposing stat profiles from 274 fitting teams reduced held-roster distribution error from 5.32 to 3.91 and mean absolute Speed error from 9.81 to 7.08. Changing both search inputs improved pooled full-game score by +0.32 [-5.89, +6.42] points. The interaction between the reply prediction and simulated mechanics changes was -1.46 [-4.01, +0.85] points. The off-diagonal implementation reproduced 40 diagonal control transcripts.

A separate first-panel diagnostic revealed the actual private stat spreads to search. It changed score by +6.08 [-2.10, +14.44] points on 128 games and was excluded from selection. The held-stat scoring adapter used the base-species identity for Mega aliases after public predictions were locked. [Calibration and private diagnostic](../sketch5-mb-tournament-spread-belief/README.md) · [Reply versus simulator factorial](../sketch5-mb-spread-factorial/README.md)

## Frozen league decision

The selection rules advanced Learned stats in reply model only.

| Study | Frozen development, 640 | Shifted, 1,280 |
|---|---:|---:|
| [rollout-precision](../sketch5-mb-rollout-precision/README.md) | — | — |
| [shared-rollout-credit](../sketch5-mb-shared-rollout-credit/README.md) | — | — |
| [tournament-spread-belief](../sketch5-mb-tournament-spread-belief/README.md) | — | — |
| [spread-factorial](../sketch5-mb-spread-factorial/README.md) | 70.93% | 65.57% |

Each champion opponent has 32.5% of the score. Independent PPO, released BC and Carol’s round 2 share the remaining 35%. All policies use native BC team preview, seeds 2–5 and the same eight-candidate, eight-world, three-turn search. Paired intervals resample reciprocal roster pairs within panel and opponent, conditional on the four available checkpoints. The final reserve of 16 teams stayed sealed.

[Earlier joint versus separate study](joint-sampling.md) · [Frozen matchup and opponent breakdown](../sketch5-mb-search-guided-heads/league-comparison.md)

### Learned stats in reply model only on 1,280 frozen games

The policy won 912, drew 0 and lost 368. The paired weighted difference from the original joint proposer was -0.46 [-2.70, +1.30] points. [Exact teams, both fours, seats and outcomes](../sketch5-mb-spread-factorial/confirmation-team-matrix.md)

| Opponent | Original | Challenger |
|---|---:|---:|
| champion-bc-reply | 58.98% | 57.81% |
| champion-heuristic | 57.81% | 57.42% |
| independent-ppo | 79.69% | 79.30% |
| released-bc | 86.72% | 87.11% |
| round2-reference | 74.22% | 74.61% |

### Learned stats in reply model only on 640 frozen games

The policy won 480, drew 0 and lost 160. The paired weighted difference from the original joint proposer was +0.35 [-0.85, +1.76] points. [Exact teams, both fours, seats and outcomes](../sketch5-mb-spread-factorial/screen-team-matrix.md)

| Opponent | Original | Challenger |
|---|---:|---:|
| champion-bc-reply | 64.84% | 64.06% |
| champion-heuristic | 64.84% | 66.41% |
| independent-ppo | 81.25% | 80.47% |
| released-bc | 85.16% | 85.16% |
| round2-reference | 77.34% | 78.91% |

## The policy that finishes the training game

The archived branch labels sampled from the initial shortlist distribution on later turns. At deployment both heads act greedily. Finishing the same branches with the actual fitted greedy policy changed 65 of 1,374 terminal outcomes. Under greedy evaluation, generating the move-choice labels with greedy continuations changed the estimated gain by -1.54 [-2.71, -0.46] points. [Sampled versus deployed continuations](../sketch5-mb-joint-continuation-credit/README.md)
