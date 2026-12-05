# What helped the joint Pokémon policy?

[Staged joint training and terminal move values](staged-joint-training.md)

[Joint training at a fixed rollout budget, shared heads and hidden-stat experiments](rollout-precision-and-beliefs.md)

[Full-game test of sampling for the proposer and final selector](joint-sampling.md)

With real search fallbacks and matched native outcomes, the jointly trained proposer and conditional selector scored **63.54%** on 128 full games. Separately fitting the two heads scored **63.54%**. The paired difference was +0.00 points [+0.00, +0.00]. [Full comparison, PPO ablations and frozen follow-up](onpolicy-search-credit.md)

Across two matched panels totaling 256 games per player, the separately learned proposer changed the score by +1.86 points [-2.68, +6.25] relative to the unchanged proposer with search deciding. On the independent panel, jointly versus separately training the proposer changed the score by +0.81 points [-2.44, +4.06] with the same search selector. [Independent replication and pooled estimates](../sketch5-mb-search-guided-heads/replication.md) · [Controlled final-move authority](../sketch5-mb-search-guided-heads/README.md)

On 128 fresh full games, jointly optimizing the two policy heads scored **46.90%**, separate training scored **50.40%**, and the corrected search incumbent scored **66.15%**. The paired effect of coupling was -3.50 points [-12.19, +5.10]. Both heads trained on terminal counterfactuals above a frozen PPO transformer. [Controlled joint training](../sketch5-mb-coupled-shortlist-choice/README.md) · [Same-board chooser diagnostic](../sketch5-mb-coupled-shortlist-choice/held-decisions.md) · [All fixtures and teams](../sketch5-mb-coupled-shortlist-choice/team-matrix.md)

For the same separately trained proposer, replacing search with the learned chooser worsened 31 game outcomes. On 16 of those fixtures, executing only the first different move and immediately returning to the search player was sufficient to reproduce the worse outcome. [Matched interventions, moves and opponents](../sketch5-mb-coupled-shortlist-choice/first-override.md)

Restoring public knockout history to the search simulator produced 469 wins in 640 games and a weighted score of **69.60%**. Paired against the same PPO selector with the old simulator, the change was +1.69 points [-0.96, +4.50]. The actor weights and search budget were identical. [Exact teams, native fours and outcomes](../sketch5-mb-fallen-allies/frozen-team-matrix.md) · [Single-turn replay evidence](../sketch5-mb-fallen-allies/replays.md)

The transformer trained to choose between search and shared PPO on real counterfactual outcomes scored **67.92%** on 640 frozen league games. It won 463, a paired weighted gain of +1.13 points [-2.01, +3.78] over the slot-averaged proposer. The earlier shared-PPO results below describe always executing PPO's own choice. [Selector and controlled comparisons](../sketch5-mb-terminal-override/README.md) · [Repeated native outcomes](../sketch5-mb-terminal-override/repeatability.md) · [Exact 640-game team and result matrix](../sketch5-mb-terminal-override/frozen-team-matrix.md)

The native-trained selector scored 68.33% on a further 128 games. Training and scoring with all four equivalent slot encodings scored 68.33%. [Full training-by-decoding factorial](../sketch5-mb-augmented-joint-actor/README.md)

Letting PPO control the rest of the current and the following turn changed 16 of 1,352 native outcomes relative to a single-order override. Offering the longer option alongside both original choices changed independently scored branch gains by +0.00 points [+0.00, +0.00]. [Two-turn counterfactuals](../sketch5-mb-two-turn-joint-option/README.md) · [Full-game paired comparison figure](../sketch5-mb-terminal-override/selector-intervals.png)

Keep the joint PPO proposer and compare complete legal move pairs in search. The new end-to-end PPO actor changed weighted score on 512 full games by **+0.81 points [-2.01, +3.76]** versus the fixed player. The independent 256-game replication estimated **-0.36 points [-4.02, +3.25]**. These measurements give us no reliable advantage from deploying the new actor.

[Paired confidence-interval figure](joint-training-intervals.png)

The slot-averaged PPO proposer scored **66.79%** on the 640 frozen full games. It won 456 games. The harder two champions carry 65% of the league weight. The 128-game panels below are for model selection. The 70% goal requires both the frozen 640-game panel and a separate 1,280-game check.

## Training both Pokémon's move together

A decision is an ordered pair of legal commands. Protect plus an attack, a switch plus the same attack, and two attacks aimed at one target are separate actions scored by the same transformer. Native BC picks the four Pokémon before turn one. The actor proposes joint commands and the planner simulates eight candidates across eight possible worlds and three turns.

Each of the four checkpoint seeds played 192 full fitting games per learner. The two arms used the same starting policy and terminal win/draw/loss reward. In one arm the critic could update the final transformer block used by the actor. In the control the critic trained its own output head on detached state features. On 128 new complete games the fixed policy scored 70.52%, the detached learner 69.71%, and the shared learner 69.71%. Sharing changed score by **+0.00 points [+0.00, +0.00]**. [PPO results and training curves](../sketch5-mb-onpolicy-final-critic/README.md)

On 128 of the same held-out fixed-policy games, Brier error averaged 0.1443 for the initial search forecast, 0.1457 for the detached critic and 0.1458 for the shared critic. Lower error means better win probabilities under the fixed continuation. [Same-board critic comparison](../sketch5-mb-onpolicy-final-critic/critic-calibration.md)

Before update 2, the value gradient had a median norm of 2.26 times the policy gradient on their common transformer block. Their inner products were negative in 15 of 24 minibatches. [Per-update gradient audit](../sketch5-mb-onpolicy-final-critic/gradient-audit.md)

Before update 3, the value gradient had a median norm of 2.75 times the policy gradient on their common transformer block. Their inner products were negative in 11 of 24 minibatches. [Per-update gradient audit](../sketch5-mb-onpolicy-final-critic/gradient-audit.md)

A third panel of 256 games per policy estimated a change of -0.36 points [-4.02, +3.25] from deploying the frozen joint PPO actor. Across all 512 selection games the change was +0.81 points [-2.01, +3.76]. [Independent replication and league decision](../sketch5-mb-joint-actor-replication/README.md)

Fielding the public correction alone scored 68.08%, the transformer correction alone 68.98%, and both corrections 69.71% on identical full games. [Separate and combined policy components](../sketch5-mb-final-actor-components/README.md)

Pooling 5,721 logged joint actions from 768 fitting games allowed a training-only critic to estimate returns for each candidate. The action-conditioned actor scored 68.25%, the state-only actor 68.25%, and the unchanged search player 69.96% on the same 128 games. The action-conditioned change was +0.00 points [+0.00, +0.00]. [Cross-fitted credit assignment and exact teams](../sketch5-mb-action-value-credit/README.md)

The training target combines a win estimate for each legal action with a propensity-weighted correction for the one actually taken. We cap that weight and use logged full-game continuation returns. The original contextual-bandit estimator motivates the correction. [Dudík, Langford and Li, 2011](https://icml.cc/2011/papers/554_icmlpaper.pdf)

On 48 separate uniformly sampled held-out positions, taking the action critic's preferred command changed native terminal win score by -1.74 points [-7.99, +4.17]. [Matched three-command terminal check](../sketch5-mb-action-value-credit/held-credit.md)

Replaying the third update reproduced all four ordinary checkpoints bit for bit. Capping the critic gradient scored 68.33% on 128 further games. Capping and projecting it scored 68.33%, a change of +0.00 points [+0.00, +0.00] relative to capping alone. Ordinary PPO scored 68.33% on the same games. [Controlled gradient test](../sketch5-mb-actor-first-joint-ppo/README.md)

The public ten-feature correction alone chose the same move as the full shared PPO scorer on 810 of 940 held-out decisions. The detached and shared critics produced identical complete transcripts on 126 of 128 fixtures. [Action-level components](../sketch5-mb-onpolicy-final-critic/actor-components.md)

## Where the credit signal comes from

With 160 fitting positions per arm, teaching PPO on turns flagged as partner-sensitive scored 66.29%. Uniform-turn PPO scored 67.02%, and their fixed policy scored 67.92% on that same 128-game panel. Of 26 held-out strict partner reversals claimed by search, both preferences reappeared in terminal results on 3, and 16 had a tied margin. [Matched terminal-return training](../sketch5-mb-competitive-final-ppo/README.md)

On random held-out decisions, choosing among three commands with three real continuations and checking with three independent continuations improved branch score by 5.35 points. On targeted decisions it improved by 7.12 points. On 19 of 48 random boards, all three orders led to the same result under each of six matched random seeds. Maintaining broad on-policy coverage matters when the actor is expected to play a whole game. [Outcome variation by number of rollouts](../sketch5-mb-competitive-final-ppo/terminal-credit.md)

In one matched replay, MB215 faced MB339. Replacing the opening Sludge Wave with a switch to Tsareena, keeping the partner's Muddy Water and returning control to the incumbent, flipped that seeded loss into a win. In another, replacing Double-Edge with Protect turned a win into a loss. [Four replay interventions](../sketch5-mb-competitive-final-ppo/matched-replays.md)

## Learning what the other side will do

Averaging opposing active-slot labels and roster rotations changed supported opponent log loss from 2.6496 to 2.5900 across 996 decisions. Exact joint accuracy moved from 30.39% to 30.74%. [Opponent forecast audit](../sketch5-mb-two-sided-slot-symmetry/forecast.md)

In full games the interaction between averaging our allied proposals and averaging the opponent forecast was +5.60 points [-2.67, +14.12]. [Full 2 × 2 on the same team pairs](../sketch5-mb-two-sided-slot-symmetry/README.md)

Choosing an entire planner from the matchup at the opening scored 68.00% with clipped PPO and 68.81% with ridge regression, against 67.92% for the stronger fixed player on its own selection panel. [Opening selector control](../sketch5-mb-matchup-ppo-router/README.md)

## How to use these results

Keep the complete joint command as the unit of action. Use full games from preview for the PPO data distribution. When collecting extra credit for an ambiguous turn, compare the incumbent order with a one-partner change and a two-partner change on matched randomness. Hold out fresh random draws for the value target and fresh team pairings for the actual promotion decision. More training positions and more repeats per position are separate budget choices.

[All 128 current evaluation fixtures and native fours](../sketch5-mb-onpolicy-final-critic/team-matrix.md) · [Earlier 128-game team matrix](../sketch5-mb-competitive-final-ppo/team-matrix.md) · [640-game league pairings, rosters and opponent weights](../sketch5-mb-benchmark-league/README.md) · [Complete league leaderboard](joint-training.md)
