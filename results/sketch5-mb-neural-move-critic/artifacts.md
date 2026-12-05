# Reproduce the neural move critic

The [full-game report](README.md) compares four policies on matched fixtures. The [single-move diagnostic](ranking.md) compares the critic's predicted gain with the outcome of changing that move. The [intervention control](gate.md) tests the neural ranking when the linear chooser decides when to replace the searched move.

The [checkpoint](models.pt) contains tensor weights for both neural players. The [raw archive](native-records.tar.gz) contains 512 primary challenger games, 256 follow-up games, 20 parity replays, and the recorded stage logs and exit codes. The first gate run used two counter names already used inside the planner. The gate ran again with separate counters. The archive includes both sets of game records and the follow-up checks every original action transcript and outcome. From the repository root:

```sh
(cd results/sketch5-mb-neural-move-critic && shasum -a 256 -c artifacts.sha256)
tar -xzf results/sketch5-mb-neural-move-critic/native-records.tar.gz
```

Restore the [374-position experiment and earlier game records](../sketch5-mb-full-menu-374/artifacts.md) for the training menus, native outcomes, independent linear chooser, and ordinary search. The [fixture manifest](../sketch5-mb-full-menu-374/inputs.json) identifies every board and evaluation game. The [team matrix](../sketch5-mb-first-disagreement/teams.md) gives both six-Pokémon rosters, the submitted fours, and the battle seeds.

Use the [project environment](../../docs/vgcbench.md) and the archived launch environment. The study entry points are:

```sh
python scripts/train_mb_neural_move_critic.py
python scripts/eval_mb_neural_move_critic.py games --jobs 48
python scripts/eval_mb_neural_move_critic.py report
python scripts/diagnose_mb_neural_move_critic.py
python scripts/ablate_mb_neural_chooser_gate.py
```

The full-game report can be reproduced directly from the archived records and fitted checkpoint. Training used deterministic full-batch AdamW for 80 steps, learning rate 0.003 and weight decay 0.01. Each model has a point fit plus 16 within-opponent-and-seed board-bootstrap fits with the same initialization. The policy bootstrap conditions on the cross-fitted critic predictions. Critic training combines terminal-score cross-entropy with squared error on within-menu advantages. The policy optimizes critic advantage with a KL penalty of 0.05 to the search prior.

