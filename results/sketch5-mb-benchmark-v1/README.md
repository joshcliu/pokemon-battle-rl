# Pokémon doubles development benchmark, v1

This scorecard measures how well a battle policy plays both sides of tournament-team matchups against a frozen opponent pool in Champions Regulation M-B. Each game begins at native BC team preview. Candidate submissions control live battle decisions. A future end-to-end track can let the candidate select its four; its scores should have a separate label.

## Calibration on Sketch5

Checkpoint seed 2 played 96 full games per candidate, split equally across the three opponents. Every candidate received the same seats and preview lineups. Times are medians over all live decisions on a shared host.

| Candidate | Released BC | Independent PPO | Frozen round-2 reference | Overall | Decision time |
|---|---:|---:|---:|---:|---:|
| Round-2 actor | 23/32 | 19/32 | 18/32 | 60/96 (62.5%) | 0.012 s |
| Heuristic search | 26/32 | 24/32 | 21/32 | 71/96 (74.0%) | 0.605 s |
| Search with BC opponent replies | 25/32 | 23/32 | 24/32 | 72/96 (75.0%) | 2.064 s |

Moving from actor to heuristic search changed the full-game score by +11.5 percentage points (paired 95% interval +6.2 to +17.7). This screen resamples its 16 disjoint roster pairings, retaining both team directions and all three opponents.

Moving from heuristic search to BC-reply search changed the full-game score by +1.0 percentage points (paired 95% interval -7.3 to +9.4). This screen resamples its 16 disjoint roster pairings, retaining both team directions and all three opponents.

The BC-reply hybrid won one more game in aggregate than heuristic search. It won one fewer game against BC and independent PPO apiece, and three more against the frozen reference. The one-seed screen supports retaining heuristic search as the faster incumbent. The full four-seed development panel and the reserved test have not been scored.

[Per-game records, candidate scores and tactical slices](scores/) · [Verified replay of a screen fixture](replays/round2-search/2-0-0-0-released-bc.json.gz) · [Reserved roster manifest](rosters.json)

## How to hill-climb

Use the screen for quick comparisons. It covers 32 tournament teams in 16 disjoint pairings, both team directions, and three opponents. Each checkpoint plays 96 games. The full development panel rotates the second roster pool by offsets 0, 1, 5 and 9. It covers 64 pairings and 384 games per checkpoint, or 1,536 games for four checkpoint seeds. The four-seed full run is the next development gate for promising changes. The initial calibration used the screen with seed 2.

Every candidate gets the same simulator seeds, seats, preview RNG and opponent versions. The primary score is the mean of the three opponent scores, equally weighted. Wins count as one point and draws as half. Report opponent rows, paired changes, per-decision times, and the public-sheet slices for rain, sun, sand, snow, Tailwind, Trick Room and redirection. The slices overlap and identify a move or ability on the roster. The replay record determines whether it was actually used.

1. Change one training or planning choice. Give the candidate a unique version label and log the same search budget and wall time.
2. Run a paired screen. Inspect both team directions, gains and regressions against each opponent, and replays from the development games.
3. Move promising candidates to the full development matrix across seeds 2–5. Compare against the incumbent on identical fixtures and keep reporting any opponent-specific regressions.
4. Freeze the finalist before opening an independent test. Sixteen tournament rosters are already reserved and unscored. Their IDs differ from all 196 prior exclusions. Six meet the stricter three-species history-overlap criterion; the full reserve shares at most four species with historical rosters and at most three between any two reserved teams. The checked-in manifest is an auditable reservation, visible to project members. Carol or another evaluator can withhold the final opponent lineup and game seeds until selection.

The released BC network is one opponent. The independent shared PPO uses its frozen 262,144-step seed-2 checkpoint. The reference actor is Carol’s frozen round-2 seed-3 policy with its usual mechanics prior and greedy joint order. All three use the same native BC preview protocol. The round-2 reference shares a training lineage with our candidates. For future benchmark versions, add a separately trained opponent family or a compatible released self-play/fictitious-play policy, and give each family equal weight. The published VGC-Bench includes those methods. [Official VGC-Bench repository](https://github.com/cameronangliss/vgc-bench)

## Running a submission on Sketch5

From the experiment checkout, load the existing runtime and run one candidate per label. A full run reuses finished screen games.

```bash
eval "$(grep -m1 '^export PYTHONPATH=' runs/sketch5-mb-gap-ppo/launch.sh)"
.venv/bin/python scripts/mb_benchmark_v1.py --candidate round2-search --seeds 2 --jobs 20
.venv/bin/python scripts/mb_benchmark_v1.py --candidate bc-reply-search --seeds 2 --jobs 20
.venv/bin/python scripts/report_mb_benchmark_v1.py round2-search-screen-2 bc-reply-search-screen-2
.venv/bin/python scripts/mb_benchmark_v1.py --candidate round2-search --replay 2 0 0 0 released-bc
.venv/bin/python scripts/mb_benchmark_v1.py --candidate round2-search --full --seeds 2 3 4 5 --jobs 20
```

For a new policy, pass `--candidate module:factory --label model-version --candidate-file path/to/checkpoint-or-manifest`. The factory takes a checkpoint seed and returns a callable accepting the player's battle view and its batched observation. It returns a legal two-slot action. A multi-checkpoint submission should supply a versioned manifest recording all constituent checkpoint hashes. Built-ins include `round2-actor`, `round2-search` and `bc-reply-search`. The runner records version information and rejects attempts to use an existing label with a changed candidate artifact. Use one active runner per submission label.

The replay command takes checkpoint seed, roster offset, zero-based A roster index, direction (0 for A, 1 for B), and opponent. It saves public Showdown events and the learner’s named joint commands and checks the result against the recorded game.

## Fixtures

For the screen use each row as A versus B and B versus A. For the full panel use the rotations listed above, wrapping at the end of column B. [Complete fixture list and roster hashes](development.json)

| A | B |
|---|---|
| MB449 | MB168 |
| MB124 | MB125 |
| MB228 | MB220 |
| MB194 | MB52 |
| MB541 | MB514 |
| MB183 | MB423 |
| MB432 | MB316 |
| MB385 | MB504 |
| MB23 | MB15 |
| MB2 | MB299 |
| MB264 | MB550 |
| MB369 | MB249 |
| MB289 | MB39 |
| MB464 | MB242 |
| MB204 | MB573 |
| MB458 | MB439 |

The two panels share the screen fixtures. The 32 teams have appeared in prior studies and are intentionally available for repeated development. The 16 reserved teams form a separate pool. For a compact second diagnostic track, collect targeting and redirection positions from other development replays, force one candidate action, then finish from that position with a common policy over several fresh battle continuations. Keep those tactical scores separate from the full-game win rate.
