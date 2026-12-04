# Expert iteration: training the policy and value on the planner's own choices

The three-step reply planner won 85.07% on its reserved test, but its policy and leaf value were trained on weaker play. Expert iteration closes that loop: the planner plays training games, the policy is trained toward the planner's choice at every searched decision and the leaf value is refitted on the outcomes, then the planner searches again with the improved networks. [Driver](../../scripts/mb_expert_iteration.py) · [Helpers and tests](../../src/pokemon_rl/expert_iteration.py)

Each round plays 2,048 training games per pilot seed on the training rosters only (3/4 against the released BC, 1/4 against another seed's policy; 1/4 of moves explore with the policy). The policy target is a softmax over the planner's eight candidates (temperature 0.05) with a cross-entropy over every legal command and a KL anchor to the previous policy. The refitted value is adopted only if its held-out Brier score improves. From round 2 the epoch with the lowest held-out cross-entropy is kept.

## Development (original 4-by-8 matrix, 2,048 paired games, MIT ORCD Engaging)

| Round | Planner | Gain vs. round 0 (95% interval) | Greedy policy + mechanics |
|---|---:|---:|---:|
| 0 (frozen reply-deep replay) | 84.86% | – | 71.19% |
| 1 | 86.57% | +1.71 (+0.00 to +3.37) | 74.02% |
| 2 | **87.16%** | **+2.29 (+0.73 to +3.91)** | 74.51% |

Round 2 added +0.59 (−0.83 to +2.00) over round 1, below the locked one-point bar for a third round, so round 2 was frozen. Intervals resample the 64 team-pairing cells. The greedy row plays the planner's prior (PPO log-probability plus fitted mechanics weights) with no search; it is not the sampled PPO. Round 1 on an 8-core Mac gave the same picture (planner +1.81, +0.24 to +3.32) on games that differ slightly from Linux because of floating-point differences; those files are in [mac/](mac).

## Third prospective test (16 new reserved rosters)

The pool was drawn before freezing with a new salt, excluding every earlier roster: at most three shared species with any earlier roster or with each other, and every set holds an item. [Protocol and selection rule](protocol.json) · [Draw](../../scripts/lock_mb_expert_iteration.cjs) · [Frozen candidate](confirmation/candidate.json)

Every scheduled game was played by the frozen round-2 planner, the frozen reply-deep planner and the original sampled PPO on the same simulator seeds and seats.

| Reserved evaluation | Original sampled PPO | Reply-deep (frozen) | Expert iteration, round 2 | Gain vs. reply-deep (95% interval) |
|---|---:|---:|---:|---:|
| Reciprocal vs. BC (8,192 games) | 58.75% | 84.24% | **86.07%** | +1.83 (−0.20 to +4.06) |
| Original Sun Room vs. BC (1,024) | 52.83% | 87.01% | **89.75%** | +2.73 (−2.34 to +8.01) |
| Reciprocal vs. independent PPO (8,192) | 50.76% | 79.47% | **82.12%** | **+2.65 (+0.49 to +4.86)** |

Expert iteration won more games in every evaluation, and on every pilot seed in the reciprocal tests (seeds 2–5 vs. BC: 85.84 / 86.04 / 86.52 / 85.89% against 84.28 / 84.72 / 84.42 / 83.54%). Only the gain against the independent PPO excludes zero; the primary gain against BC is just short. The gain over the original PPO is +27.32 points (+22.52 to +31.80) against BC.

We checked all 52,224 game records (seats, simulator seeds, starting fours and outcomes; matched opponent lineups across methods and matched previews for both planners). The SHA-256 of the game archive is `a30c5d3d48cab3e31d84ad598d1f2a7afe9ec744981cdfcacd609e7eebc1e041`. [Raw games](confirmation/games.csv.gz) · [Every matchup](confirmation/matchups.csv) · [Effects and intervals](confirmation/results.csv) · [Frozen round-2 weights](weights/round-2)

## Heuristic opponents (measurement only)

After the test, the frozen round-2 planner also played VGC-Bench's three heuristic bots from poke-env 0.16.1. The `baselines.py` file's SHA-256 matches the pinned VGC-Bench copy. The bots played the same 16 reserved rosters, 4 games per direction per cell per seed, on simulation base 993M. They kept the BC player's team preview, so only the battle pilot changed. Nothing was selected from these games, and no other method was run on them, so they show how strong the planner is but not how much expert iteration added. [Script](../../scripts/broad_opponents_mb_expert_iteration.py) · [Slurm job](../../scripts/engaging/broad.sbatch)

| Opponent (2,048 games each) | Expert iteration, round 2 | 95% interval |
|---|---:|---:|
| Random | 99.41% | 98.34–100.00 |
| Max base power | 94.24% | 90.53–97.07 |
| Simple heuristics | 86.13% | 81.05–91.02 |

The rate against simple heuristics equals the rate against the BC player it trained with (86.07%). The lowest result is still the independent PPO (82.12%). Losses against simple heuristics concentrate on a few learner rosters (MB29 and MB325 won 70%). [Scores](broad-opponents/results.csv) · [Games](broad-opponents/games.csv.gz)

## More opponents and where the planner loses

BC with other team previews, PPO exploiters, four reward-shaped style bots and an analysis of the remaining losses are summarized in [OPPONENTS.md](OPPONENTS.md).

## Reproduce

Set up the project and pinned assets as in [docs/vgcbench.md](../../docs/vgcbench.md), then run one round with `scripts/run_mb_expert_iteration_local.sh` or, on a Slurm cluster, [scripts/engaging/round.sbatch](../../scripts/engaging/round.sbatch) (round 2: `ROUND=1`). The test runs with [scripts/engaging/confirm.sbatch](../../scripts/engaging/confirm.sbatch). Every stage skips finished work, so preempted jobs resume.
