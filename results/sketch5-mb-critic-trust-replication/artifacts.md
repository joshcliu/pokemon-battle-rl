# Reproduce the critic trust comparison

The [experiment report](README.md) contains the full-game comparisons against the two frozen learned policies and ordinary search. The [team matrix](teams.md) gives both team sheets, native fours, seats, model seeds, and battle seeds for every training start and evaluation fixture.

The [native records](native-records.tar.gz) include the captured first replacement disagreements, paired returns, replay-parity records, all new league games, and logged stage exit codes. The [trust coefficients](trust.json) and [fitting labels](calibration.json) are stored directly in this directory. Restore the [previous neural and linear components](../sketch5-mb-neural-move-critic/artifacts.md) and use the project's [VGC-Bench environment](../../docs/vgcbench.md).

From the repository root, verify and extract the new archive, then reproduce the report with the Sketch5 launch environment.

```sh
(cd results/sketch5-mb-critic-trust-replication && shasum -a 256 -c artifacts.sha256)
tar -xzf results/sketch5-mb-critic-trust-replication/native-records.tar.gz
python scripts/report_mb_critic_trust_replication.py
```

The [study runner](../../scripts/mb_critic_trust_replication.py) has stages for schedule locking, collecting first disagreements, generating paired terminal returns, fitting, parity replays, the three frozen policies and the new challenger. The archived manifest fixes all matchups, and the decision lock records the fitted parameters before challenger games. The [fixture results](evaluation.json) preserve the outcomes, both lineups and action-transcript digests.

