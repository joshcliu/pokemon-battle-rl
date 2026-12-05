# Reproduce the 374-position comparison

The [team matrix](../sketch5-mb-first-disagreement/teams.md) names both six-Pokémon rosters and the four submitted at preview for each fixture. The [input manifest](inputs.json) identifies the exact training turns, saved-state digests, model seeds, and 256 full games. The [training fit](training.json) includes the predictions with both rosters left out of fitting. The [primary full-game comparison](README.md), [proposer-only comparison](proposer-only.md), and [single-decision diagnostic](opportunity.md) use these inputs. Each full-game comparison measures the policies on matched fixtures against five common opponents.

## Raw records

The [native records](native-records.tar.gz) contain both reconstructed eight-action menus, their public features, the paired terminal continuations, and every newly played game. The archive also contains each completed run stage's log and exit code. From the repository root, restore it with:

```sh
(cd results/sketch5-mb-full-menu-374 && shasum -a 256 -c artifacts.sha256)
tar -xzf results/sketch5-mb-full-menu-374/native-records.tar.gz
```

The [earlier archive](../../docs/sketch5-artifacts/README.md) explains how to restore `joint-training-final.tar.zst`. It supplies the earlier roll-ins, original narrow-route continuations, and the ordinary-search and historical comparison games reused here. The fitted coefficients for the [joint heads](allordersjoint.json) and [independent heads](allordersseparate.json) are included in this directory. Each head file contains the proposer and chooser coefficients.

## Report entry points

Use the project's [VGC-Bench environment](../../docs/vgcbench.md), including the public simulator and the environment exports from the archived Sketch5 launch scripts. From the repository root with the run records restored, the entry points are:

```sh
python scripts/eval_mb_full_menu_374.py report
python scripts/ablate_mb_full_menu_374.py report
python scripts/diagnose_mb_full_menu_374.py
python scripts/diagnose_mb_full_menu_374.py --by-opponent
```

The [opponent breakdown](opponent-diagnostic.md) pairs the full-game changes with the single-decision diagnostic for each of the five opponents.

The main report checks the registered input and model hashes. It recounts individual win, draw and loss records, checks lineups against ordinary search, reproduces the earlier control scores, and computes the paired intervals from the reciprocal team assignments. The [recount](recount.json) gives the seeds and opponent weights. The [fixture-level results](selection.json) contain action-transcript digests and outcomes.

