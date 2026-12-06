# Sketch5 experiment archive

The [experiment release](https://github.com/joshcliu/pokemon-battle-rl/releases/tag/sketch5-research-2026-12-05) contains trained checkpoints, training and evaluation records, and run-specific scripts from the planner follow-ups. The [archive index](artifact-index.json) maps each study to a downloadable file. The [SHA-256 list](SHA256SUMS) records each archive's digest. Every archive extracts from the repository root into `runs/`.

| To inspect | Repository record | Run archive |
|---|---|---|
| Spend a fixed search budget on competing linear and neural moves | [Matched 512-game evaluation](../../results/sketch5-mb-disagreement-search-budget/README.md) and [per-fixture budgets](../../results/sketch5-mb-disagreement-search-budget/caps.json) | [Metered native records](../../results/sketch5-mb-disagreement-search-budget/artifacts.md) |
| Replication of the gated neural critic on 512 fresh games per policy | [Paired comparison](../../results/sketch5-mb-critic-trust-replication/README.md) and [team matrix](../../results/sketch5-mb-critic-trust-replication/teams.md) | [Trust coefficients, paired terminal draws and full games](../../results/sketch5-mb-critic-trust-replication/artifacts.md) |
| Neural action-value ranking and an offline policy trained on critic rewards | [Full-game comparison](../../results/sketch5-mb-neural-move-critic/README.md), [held-roster ranking](../../results/sketch5-mb-neural-move-critic/ranking.md), and [linear intervention rule](../../results/sketch5-mb-neural-move-critic/gate.md) | [Trained models and native game records](../../results/sketch5-mb-neural-move-critic/artifacts.md) |
| Eight-move chooser fitted on the same 374 positions as the narrow chooser | [Matched 256-game comparison](../../results/sketch5-mb-full-menu-374/README.md) and [reproduction guide](../../results/sketch5-mb-full-menu-374/artifacts.md) | [New native records](../../results/sketch5-mb-full-menu-374/native-records.tar.gz) and `joint-training-final.tar.zst` |
| Joint training with a chooser that can select any searched order | [Eight-move comparison](../../results/sketch5-mb-full-menu-credit/README.md) and [256-game team matrix](../../results/sketch5-mb-first-disagreement/teams.md) | `joint-training-final.tar.zst` |
| Credit assignment, first disagreements and paired replays | [Joint targets](../../results/sketch5-mb-first-joint-credit/README.md), [replay interventions](../../results/sketch5-mb-first-joint-credit/replays.md) and [complete-menu diagnostic](../../results/sketch5-mb-eight-order-opportunity/README.md) | `joint-training-final.tar.zst` |
| Actor distillation, actor-guided search, iterative self-play and BC actor / PPO critic comparisons | [Self-play](../../results/sketch5-mb-iterative-selfplay/README.md), [actor-guided search](../../results/sketch5-mb-actor-guided-search/README.md), [actor swap](../../results/sketch5-mb-bc-planner/README.md) and [critic comparison](../../results/sketch5-mb-ppo-critic/README.md) | `actor-critic-and-self-play.tar.zst` |
| Earlier planner, reward, PPO and five-opponent league experiments | [League leaderboard](../../results/sketch5-mb-seventy/joint-training.md), [joint training studies](../../results/sketch5-mb-seventy/staged-joint-training.md) and [planner-gap PPO](../../results/sketch5-mb-gap-ppo/README.md) | Find the run directory in the archive index. |

## Restore and check the eight-move result

From a clean checkout of the release tag, download the small final-study archive into a directory of your choice. With GitHub CLI, `zstd`, and a tar implementation that supports Zstandard, run:

```sh
gh release download sketch5-research-2026-12-05 --repo joshcliu/pokemon-battle-rl --pattern joint-training-final.tar.zst
python3 - <<'PY'
import hashlib
from pathlib import Path

archive = Path("joint-training-final.tar.zst")
expected = dict(line.split()[::-1] for line in Path("docs/sketch5-artifacts/SHA256SUMS").read_text().splitlines())
assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected[archive.name]
PY
tar --zstd -xf joint-training-final.tar.zst
```

The individual game records for the three learned eight-move players are in `runs/sketch5-mb-full-menu-credit/games/`. Ordinary search was evaluated once on the identical schedule and its records are in `runs/sketch5-mb-first-disagreement/games/jointproposerwithsearch/`. The [selection file](../../results/sketch5-mb-full-menu-credit/selection.json) contains the fixture-level comparisons, both native lineups, model seeds, per-opponent totals and paired intervals. The [recount](../../results/sketch5-mb-full-menu-credit/recount.json) records the verified weighted scores.

For retraining, install the simulator and VGC-Bench dependencies as described in the [environment guide](../vgcbench.md), restore the run archives that contain the historical checkpoints and fixtures, and follow the study's locked protocol. The direct fitting entry point for the first-disagreement two-way credit study is [fit_mb_first_joint_credit.py](../../scripts/fit_mb_first_joint_credit.py). Its original launcher dispatch and the recovery are recorded in the study's [fit receipt](../../results/sketch5-mb-first-joint-credit/fit-entrypoint.json).

The older native evaluation batches for [policy iteration](../../results/sketch5-mb-policy-iteration/native-evaluation-batches.tar.gz) and [the post-training pilot](../../results/sketch5-mb-posttraining-pilot/native-evaluation-batches.tar.gz) are compressed separately in the repository and also extract from the repository root.
