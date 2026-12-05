# Does practice from midgame positions improve full battles?

Opening-only PPO won **1,468/2,048** (71.68%). Mixed-start PPO won **1,452/2,048** (70.90%). The paired change was **-0.78 percentage points** (95% interval -5.96 to +4.05). Both policies played from normal team preview against released VGC-Bench BC, with their greedy battle actors and native BC lineups on both sides.

| Training seed | Opening-only wins / 512 | Mixed-start wins / 512 | Difference in points |
| ---: | ---: | ---: | ---: |
| 2 | 360 | 359 | -0.20 |
| 3 | 376 | 368 | -1.56 |
| 4 | 366 | 360 | -1.17 |
| 5 | 366 | 365 | -0.20 |

Mixed starts picked up 184 wins on fixtures the control failed to win and gave up 200 wins on fixtures the control won. The bootstrap resamples training seeds, the two team pools and seat-stratified simulator replicates, keeping both roster assignments paired. [Paired scores](summary.json) · [Every game](games.csv.gz) · [Per-team wins](per-team.csv)

## What changed in training

Both arms started from Carol Li’s matched round-2 checkpoint, used terminal win/draw/loss rewards and received 16,384 new PPO decisions per seed. The mixed arm requested 50% openings, 25% starts after two learner decisions, and 25% after four. A game that had already ended at the requested depth reverted to its opening. Each archived prefix was replayed against the original frozen BC opponent. The handoff check compared the observation and legal mask with the original trajectory.

Across the four seeds the control finished 6,622 practice games and the mixed arm finished 7,789. Of the mixed arm’s finished games, 3,844 started after a prefix. Reconstructing those starts and any final unfinished episode consumed 11,498 extra simulator decision requests across the four runs. Median elapsed learner time was 12.3 minutes for the control and 13.3 for mixed starts on shared Sketch5 hardware. [Training counts and timings](training-cost.csv) · [Archive handoff audit](reset-audit.csv)

## Exact team matrix

Training used each seed’s 256 recorded fixtures across the 28- and 20-team pools. For evaluation, each team in development A faced each team in development B, in both roster assignments. Every seed and directed pairing had eight simulator replicates with alternating seats. The 12 teams were held out of this PPO training and had been used in earlier development studies.

| Pool | Teams |
| --- | --- |
| Training A | MC461-MB, MB537, MB51, MB45, MB503, MB56, MB156, MB190, MB306, MB374, MB76, MB239, MB314, MB232, MB17, MB497, MB177, MB388, MB346, MB19, MB31, MB277, MB567, MB498, MB248, MB270, MB64, MB506 |
| Training B | MB501, MB245, MB269, MB387, MB106, MB90, MB40, MB102, MB319, MB365, MB13, MB434, MB429, MB551, MB205, MB539, MB300, MB165, MB466, MB342 |
| Development A | MB566, MB482, MB561, MB296 |
| Development B | MB252, MB475, MB380, MB140, MB330, MB291, MB549, MB463 |

[Prespecified pilot](../../docs/midgame-starts.md) · [Trainer and evaluation](../../scripts/mb_midgame_starts.py) · [Run hashes](protocol.sha256)
