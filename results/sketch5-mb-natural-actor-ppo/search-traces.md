# Where did PPO change actual games?

We replayed the incumbent and the paired-return policy from native preview in all 128 validation games. The paired-return transcripts matched the evaluation digests. The incumbent reproduced the archived outcome, turn count and both fours in every game.

| Policy | Full game transcripts changed | Terminal outcomes changed |
|---|---:|---:|
| Equal-budget terminal PPO | 10 | 0 |
| PPO with paired returns | 10 | 0 |
| Short terminal PPO | 9 | 0 |

On the common trajectory through the first differing command, the incumbent and paired-return actor shared 1164 decision requests. Both searched on 948. The set of shortlisted moves changed on 50 of those searches, and its ordered list changed on 176. The executed joint command first diverged in 10 games. The count includes 0 divergences where both policies used their fallback.

[Exact teams, lineups, seeds and comparison counts](search-traces.json) · [Full-game results](README.md) · [Changes in partner credit](partner-credit.md)
