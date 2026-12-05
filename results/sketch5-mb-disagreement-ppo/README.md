# Does training on planner disagreements improve Pokémon doubles play?

We compared Carol Li’s frozen round-2 policy, a terminal-reward PPO update from that policy, and the same PPO update with the planner's recommended move as an additional target whenever the parent and planner disagreed. All experiments ran on Sketch5.

## Results

### Direct play on fresh teams

| Opponent | Wins | Losses | Ties | Score | Adjusted interval |
|---|---:|---:|---:|---:|---:|
| Carol’s round 2 | 513 | 511 | 0 | 50.10% | 46.48 to 53.12% |
| Outcome-only PPO | 528 | 496 | 0 | 51.56% | 48.53 to 54.49% |

Each row contains 512 fixtures played both ways. Against round 2 the candidate swept 46 fixtures and lost both games in 45. Against outcome-only PPO it swept 47 and lost both in 31. Both percentages are compatible with even play.

### Common opponent

| Deployment | Carol’s round 2 | Outcome-only PPO | Disagreement PPO |
|---|---:|---:|---:|
| Standalone | 1,430/2,048 (69.82%) | 1,430/2,048 (69.82%) | 1,435/2,048 (70.07%) |
| Three-turn search | 869/1,024 (84.86%) | 871/1,024 (85.06%) | 865/1,024 (84.47%) |

Paired changes in win rate, in percentage points, for disagreement PPO. The standalone intervals adjust for the two control comparisons. The secondary search intervals are nominal 95%.

| Deployment | Control | Difference | Interval | Newly won | Newly lost |
|---|---|---:|---:|---:|---:|
| Standalone | Carol’s round 2 | +0.24 | -2.15 to +2.59 | 87 | 82 |
| Standalone | Outcome-only PPO | +0.24 | -1.76 to +2.39 | 92 | 87 |
| Three-turn search | Carol’s round 2 | -0.39 | -2.54 to +1.85 | 22 | 26 |
| Three-turn search | Outcome-only PPO | -0.59 | -2.83 to +1.47 | 24 | 30 |

### Changes in move choice

We found 3,200 disagreements in 8,412 searched training decisions across 1,024 battles. On 128 separate probe battles, the targeted update adopted 23 of 479 planner moves where parent and planner disagreed. Outcome-only PPO adopted 5. Of the 714 moves where the parent and planner already agreed, the targeted update preserved 684 and outcome-only PPO preserved 701. That left only one additional match to the planner across all 1,193 searched probe positions.

[Common-opponent results, intervals and checkpoint breakdown](summary.json) · [Direct results](direct.json) · [Direct battles](games-direct.csv.gz) · [Standalone battles](games-greedy.csv.gz) · [Search battles](games-search.csv.gz) · [Collection counts](collection.json)

## Design

Four independent parent checkpoints each generated 256 training and 32 held-out probe games. The parent sampled the actual moves. Both updates learned from the same complete games. Only the disagreement-trained policy received planner labels, using hard cross-entropy at weight 1.0. Both updates ran three epochs at the same learning rate with the same minibatch order. A proposal to change a move indicates the planner’s preference. The subsequent battle evaluations measure its benefit.

We locked 16 legal Regulation M-B rosters before collection, after excluding 132 earlier project rosters. No selected roster shares more than three species with a roster on the exclusion list or another new roster. A scan of earlier project result tables, reports, JSON manifests and compressed game logs found no references to any of the 16 IDs. Freshness is relative to this project. The released opponent’s original training corpus was outside this check.

The common-opponent evaluation crosses two groups of eight rosters, exchanges team assignments, balances simulator sides, and fixes starting lineups, opponents and random seeds across methods. The standalone comparison is primary. Three-turn search uses the same computation budget and round-2 leaf weights for each actor. The direct test exchanges the competing policies across both rosters on identical setups. All intervals resample both roster axes with the four training checkpoints held fixed. The two primary contrasts use 97.5% intervals apiece.

[Training and common-opponent protocol](protocol.md) · [Direct-match protocol](head-to-head-protocol.md) · [Test teams and exclusion list](rosters.json) · [Positions and chosen move codes](positions.csv.gz) · [Model hashes](candidates.sha256)

## Reproduction on Sketch5

The earlier planner-feedback checkout contains Carol’s published weights and the pinned Pokémon Showdown and VGC-Bench assets. From that checkout, use the following commands.

```sh
export PATH="$PWD/.cache/node-runtime/node_modules/.bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source:$PWD/scripts"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
node scripts/lock_mb_disagreement.cjs
.venv/bin/python scripts/mb_disagreement_ppo.py collect --jobs 40
.venv/bin/python scripts/audit_mb_disagreements.py
.venv/bin/python scripts/mb_disagreement_ppo.py fit --jobs 4
.venv/bin/python scripts/mb_disagreement_ppo.py standalone --jobs 20
.venv/bin/python scripts/mb_disagreement_ppo.py search --jobs 48
.venv/bin/python scripts/direct_mb_disagreement_ppo.py play --jobs 18
.venv/bin/python scripts/direct_mb_disagreement_ppo.py report
.venv/bin/python scripts/report_mb_disagreement_ppo.py
```
