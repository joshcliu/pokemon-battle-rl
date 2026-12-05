# Where does the learned spread distribution change outcomes?

Each player saw the same public data and searched the same eight worlds. Swapping the two diagonal profile tables reproduced 40 full-game control transcripts. Each row used 256 complete games, split across two independently seeded panels.

| Spreads in reply model | Spreads in simulated mechanics | First 128 | Second 128 | Pooled score | Change vs original, points [95%] |
|---|---|---:|---:|---:|---:|
| Original | Original | 64.35% | 69.31% | 66.83% | Reference |
| Learned | Learned | 69.71% | 64.60% | 67.16% | +0.32 [-5.89, +6.42] |
| Original | Learned | 70.35% | 63.79% | 67.07% | +0.24 [-5.74, +6.21] |
| Learned | Original | 65.00% | 71.75% | 68.38% | +1.54 [-0.41, +3.57] |

The interaction between changing the reply input and changing the simulated world was -1.46 [-4.01, +0.85] points. The locked selection decision was learnedspreadreply.
The screen score was 70.93% on 640 games.
The confirmation score was 65.57% on 1280 games.

[Public forecast fit and validation-only diagnostic](../sketch5-mb-tournament-spread-belief/README.md) · [Exact teams and submitted fours](../sketch5-mb-rollout-precision/teams.md) · [Factorial comparisons](selection.json) · [Protocol](protocol.md)
