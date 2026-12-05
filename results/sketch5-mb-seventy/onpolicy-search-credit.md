# Which parts of joint training improved full games?

![Paired full-game effects of training each decision](joint-execution-effects.png)

The incumbent that uses its jointly trained head to propose moves and lets search make the final choice scored 70.59% on 640 development games and 66.03% on 1,280 shifted games. All new studies retained its native preview, five opponents, four seeds, and eight candidates, eight worlds and three turns.

## Training both stages on the same terminal outcomes

The jointly optimized proposer and chooser scored **63.54%** across 128 full games. Training each with the other held at its initial distribution scored **63.54%**. The paired effect of joint training was **+0.00 points [+0.00, +0.00]**. Deploying both joint heads contributed +0.00 points [+0.00, +0.00] beyond their individual deployment effects. These intervals resample reciprocal roster pairs within opponent and condition on the four model seeds.

The proposer alone scored 63.54%, the conditional chooser alone 64.27%, and the original proposer with search 64.27%. [Factorial experiment and exact teams](../sketch5-mb-coupled-executed-moves/README.md)

## Giving the proposer credit for realized moves

Across two independent 128-game panels, on-policy terminal PPO scored 70.60%, PPO with paired native endings 71.46%, and the original proposer 73.73%. The additional simulator feedback changed the score by +0.85 points [-2.07, +3.90]. On 432 later training boards, the first matched-outcome update changed a subsequent single-turn intervention's estimated win score by +0.22 points relative to ordinary PPO. [Full games and exact team matrix](../sketch5-mb-onpolicy-search-credit/README.md) · [Prospective single-turn estimates](../sketch5-mb-onpolicy-search-credit/prospective-turns.md)

On the second study’s 128 games, regularized policy improvement scored 63.54% from public features and 64.35% when the final transformer block and joint-action head also trained. The paired architecture change was +0.81 points [+0.00, +2.44]. This panel also supplied the coupled-head factorial. [Architecture study and team matrix](../sketch5-mb-executed-offer-distillation/README.md)

## Frozen benchmark

| Treatment study | Selected | Development, 640 | Shifted matchups, 1,280 |
|---|---|---:|---:|
| [onpolicy-search-credit](../sketch5-mb-onpolicy-search-credit/README.md) | None | — | — |
| [executed-offer-distillation](../sketch5-mb-executed-offer-distillation/README.md) | None | — | — |
| [coupled-executed-moves](../sketch5-mb-coupled-executed-moves/README.md) | None | — | — |
| [public-move-locks](../sketch5-mb-public-move-locks/README.md) | None | — | — |

## Single moves on held training matchups

On 80 boards whose roster pairing was excluded from the joint fit, the coupled player's one-move gain was +0.24 points against the unchanged search action, with paired 95% interval [-4.31, +5.90]. Choosing both decisions on two native draws and scoring on a third yielded +1.60 points [-3.39, +7.50]. [Physical decisions and all held boards](../sketch5-mb-coupled-executed-moves/held-turns.md)

Every displayed frozen score was recounted from individual game records with matching seeds, seats, rosters, and both submitted fours. Each shifted panel used different roster pairs and simulator seeds. The 16 final-reserve teams remained outside these studies.

[Public move-lock control](../sketch5-mb-public-move-locks/README.md) · [Original frozen scores and full matchup comparison](../sketch5-mb-search-guided-heads/league-comparison.md)

[Why the final chooser retained search](../sketch5-mb-coupled-executed-moves/authority.md) · [Follow-up sampling experiment](joint-sampling.md)
