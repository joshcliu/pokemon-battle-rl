# Reproduce the fixed-budget search experiment

The [report](README.md) includes the normal-play and exact whole-game cost comparisons. The [pooled-budget comparison](suite.md) reallocates funding across fixtures, and the [single-move diagnostic](terminal-diagnostic.md) scores nominations against independently measured terminal outcomes. The [fixture manifest](inputs.json) fixes the preceding experiment's 512 games. The [team matrix](../sketch5-mb-critic-trust-replication/teams.md) identifies the six Pokémon, submitted four, leads, seat, opponent, and battle seed for each side.

Restore the [preceding replication](../sketch5-mb-critic-trust-replication/artifacts.md) and its neural and linear policy prerequisites. The [new native records](native-records.tar.gz) store the scored trajectories, per-decision requested, started and completed work counts, replays and stage exit codes. The [per-fixture budget file](caps.json) maps each exact comparison to its raw ordinary, targeted or uniform record. With the original project environment, run from the repository root:

```sh
(cd results/sketch5-mb-disagreement-search-budget && shasum -a 256 -c artifacts.sha256)
tar -xzf results/sketch5-mb-disagreement-search-budget/native-records.tar.gz
python scripts/mb_disagreement_search_budget.py prepare
python scripts/report_mb_disagreement_search_budget.py
python scripts/suite_mb_disagreement_search_budget.py
python scripts/diagnose_mb_disagreement_search_budget.py
```

In a new experiment workspace the [study runner](../../scripts/mb_disagreement_search_budget.py) supports the preparation, parity sample, normal play and capped replay stages. Preparation creates a metered adapter for the same frozen native simulator, preserving ordinary random world indices across split calls. Every extra simulated move comes from a legal candidate in the live public search.

