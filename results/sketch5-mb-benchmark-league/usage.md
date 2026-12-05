# Running a league comparison on Sketch5

A game begins at native VGC-Bench BC preview. A submission controls the battle decisions from its own player view. Each roster pair plays in both directions against all five frozen opponents. The score is the weighted mean of the five per-opponent full-game scores. Each win contributes one point and a draw contributes half. All candidates receive the same simulator seed, seat and submitted lineups on each fixture. The scoreboard also retains the raw counts so weight changes between benchmark versions are visible.

The calibration offset is 0. The regular development screen uses offset 1. The full development panel uses offsets 1, 5 and 9. An offset of 1 pairs the first A roster with the second B roster, wrapping around at the last B entry. This gives 160 games per screen per checkpoint or 480 games per full panel per checkpoint. Four-checkpoint totals are 640 and 1,920, respectively. The 16 reserved rosters belong to the separate final test. [Frozen teams, opponents and inputs](protocol.json) · [Fixed scoring weights](weights.json)

## Compare a new actor

Use the existing experiment checkout and the original Sketch5 runtime. A submission can load a round-2-compatible PyTorch state dict or a checkpoint containing it under `model`. Use a unique label per model version and deployment mode. A seed placeholder allows the same command to cover all four checkpoints.

```bash
eval "$(grep -m1 '^export PYTHONPATH=' runs/sketch5-mb-gap-ppo/launch.sh)"

.venv/bin/python scripts/mb_benchmark_league.py --mode actor --panel screen \
  --label challenger-actor --checkpoint 'runs/my-training/policy-{seed}.pt' --seeds 2 3 4 5
.venv/bin/python scripts/mb_benchmark_league.py --mode heuristic --panel screen \
  --label challenger-search --checkpoint 'runs/my-training/policy-{seed}.pt' --seeds 2 3 4 5

.venv/bin/python scripts/compare_mb_benchmark_league.py round2-actor challenger-actor --seeds 2 3 4 5
.venv/bin/python scripts/compare_mb_benchmark_league.py round2-heuristic challenger-search --seeds 2 3 4 5
```

For the expanded development comparison, run the baseline and challenger with `--panel full`, then pass the same panel to the comparison command. The runner reuses completed games. It checks the candidate checkpoint for each label and seed, and each comparison verifies lineups and fixture identity. The paired intervals resample roster pairs on the screen and both roster pools on the full panel. They condition on the checkpoints played.

## Hill-climbing with reinforcement learning

Select gameplay changes on development performance. Keep per-opponent results visible so an improvement against one snapshot can be weighed against regressions elsewhere. The actor-only track measures the learned policy. The fixed-search track gives each new actor the same three-turn search, root proposal budget, hidden-world count, leaf evaluator and mechanics coefficients. Reporting both reveals whether a policy improvement transfers to the deployed bot. Keep a frozen copy of each opponent for the lifetime of this leaderboard. A stronger future league can use a new version.

The first challenger runs with `.venv/bin/python scripts/mb_league_ppo_pilot.py --jobs 12`. It starts from the seed-2 round-2 actor and collects three batches of 40 full games on the historical training roster pool. Each batch plays eight games against each opponent, with loss terms weighted to match the calibrated opponent mixture. The learner samples legal joint orders at temperature 0.70. Each complete episode supplies terminal rewards of +1, 0 or −1. The update uses generalized advantage estimation with gamma 1 and lambda 0.95, a clipped PPO objective (0.20), two optimizer epochs and a learning rate of 0.0001. The output action, expert output and critic heads train. Search is available to the two champion opponents during data collection. The final checkpoint is evaluated both greedily and with the incumbent heuristic search. [Training fixture manifest](ppo-pilot/training-protocol.json)
