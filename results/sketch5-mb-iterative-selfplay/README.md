# Does refreshing the self-play opponent improve the battle actor?

The rolling actor won 534 of 1,024 mirrored games against the fixed-opponent actor (52.15%, 95% interval 46.19–57.32%). Against released VGC-Bench BC, both additional PPO runs finished close to the starting actor. The starting actor retained the highest observed win rate with three-turn search.

| Battle policy | Actor alone against BC | Actor with three-turn search against BC |
| --- | ---: | ---: |
| Starting distilled PPO | 1,273/2,048 (62.16%) | 1,777/2,048 (86.77%) |
| PPO against the fixed starting actor | 1,305/2,048 (63.72%) | 1,756/2,048 (85.74%) |
| PPO against a refreshed opponent | 1,285/2,048 (62.74%) | 1,745/2,048 (85.21%) |

Refreshing the opponent changed the external win rate by −0.98 percentage points with the actor alone (paired 95% interval −6.54 to +4.20) and −0.54 points with search (−4.98 to +4.25), relative to training against the fixed starting actor. Relative to the starting actor, rolling self-play changed win rate by +0.59 points alone (−4.88 to +6.45) and −1.56 points with search (−5.18 to +2.00). This four-generation run leaves incremental benefit from opponent refresh uncertain. [Intervals and seed breakdown](summary.csv) · [Per-team wins](per-team.csv) · [External games](games.csv.gz) · [Mirrored head-to-head games](head-to-head.csv.gz)

## Matched PPO training

Each run starts from the seed-matched three-layer distilled PPO battle actor. The first 4,096 learner decisions produce a single shared checkpoint per seed. From there, the **fixed** run always plays the starting actor, and the **rolling** run plays a frozen copy of its own latest checkpoint. Only the learner receives gradient updates. Both players sample legal joint actions at training time. The released VGC-Bench behavior-cloned (BC) policy chooses the four Pokémon on each side throughout.

Each learner gets four generations of 4,096 decisions, totaling 16,384 additional decisions per seed. Seeds are 2, 3, 4, and 5. The optimizer state carries across generations. Four independent simulators reset at each generation boundary. The remaining unfinished trajectories are bootstrapped in the last update. Both runs draw training rosters and simulator seeds from the same ordered schedule at each generation. Battle lengths determine how many fixtures each run reaches within its decision budget.

PPO uses terminal win/draw/loss rewards of +1/0/−1, Adam at 0.00002, a 256-decision rollout, three optimization epochs of 32-decision minibatches, a 0.2 ratio clip, γ = 0.99, λ = 0.95, a 0.5 value-loss coefficient and a 0.005 entropy bonus. Training uses sampled actor moves. The three-turn search and its position scorer are fixed evaluation components. [Training and evaluation](../../scripts/mb_iterative_selfplay.py) · [Checkpoint hashes and completed games](training.csv)

## Exact team matrix

Each training fixture draws one roster from each pool. The learner and opponent exchange pools on half the scheduled fixtures. The episode files record which policy piloted each team and the four Pokémon brought to that game. [Episode logs](training/) · [Roster paths and source revisions](../sketch5-mb-policy-iteration/protocol.json)

| Pool | Teams |
| --- | --- |
| Training A, 28 | MC461-MB, MB537, MB51, MB45, MB503, MB56, MB156, MB190, MB306, MB374, MB76, MB239, MB314, MB232, MB17, MB497, MB177, MB388, MB346, MB19, MB31, MB277, MB567, MB498, MB248, MB270, MB64, MB506 |
| Training B, 20 | MB501, MB245, MB269, MB387, MB106, MB90, MB40, MB102, MB319, MB365, MB13, MB434, MB429, MB551, MB205, MB539, MB300, MB165, MB466, MB342 |
| Development A, 4 | MB566, MB482, MB561, MB296 |
| Development B, 8 | MB252, MB475, MB380, MB140, MB330, MB291, MB549, MB463 |

The external opponent is the released VGC-Bench BC battle policy. Every development A team plays every development B team, with each policy piloting each roster in turn. Each of the 64 directed pairings gets eight simulator seeds per training seed, balanced between simulator seats. All methods use the same native BC lineups and simulator seeds. Standalone actors choose the highest-probability legal joint move. With search, the actor proposes up to eight moves and breaks near ties after three-turn forecasts. The starting actor's game records come from the matched earlier evaluation. The separate 16-team confirmation pool is reserved. [Starting actor evaluation](../sketch5-mb-actor-guided-search/README.md)

The direct head-to-head uses the same 64 directed fixtures and the first two simulator seeds per fixture. We replay each game with the controllers exchanged, keeping the teams, seats and four-Pokémon lineups fixed. Both controllers use their highest-probability legal joint move. Reported intervals use the project's paired bootstrap over training seeds, the two roster pools and simulator replicates, with directions paired and seats stratified. Swapped controller assignments are averaged before bootstrapping. [Analysis](../../scripts/report_mb_iterative_selfplay.py)
