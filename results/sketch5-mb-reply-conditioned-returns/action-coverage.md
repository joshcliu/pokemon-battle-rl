# Where the allied chooser changed play

The terminal-trained actor learned from positions where an informed search disagreed with its public counterpart. Only those two moves received paired terminal labels at each fitting position. Deployment allowed the correction to choose among all eight candidates. This audit replays the 996 held-out decisions with frozen public forecasts and assigns the checkpoint belonging to each matchup.

| Held-out turns | Turns | Actor changed | Chose the informed alternative | Chose a move outside the original and informed choices |
|---|---:|---:|---:|---:|
| Teacher agreed with original | 808 | 182 | 0 | 182 |
| Teacher preferred an alternative | 188 | 98 | 55 | 43 |

The actor changed 280/996 decisions. Of its changes, 225/280 fell outside the two choices compared by the training procedure. The prefix, native fours, historical result and turn count were verified for all 128 complete replays. These decisions came from the archived trajectories. Full games measure performance after the challenger’s own deviations.

[All audited actions](action-coverage.json) · [Full-game outcomes](README.md) · [Terminal repeatability](return-reliability.md)
