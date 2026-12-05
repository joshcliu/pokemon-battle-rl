# What happened on PPO disagreements?

Each row below represents a different native game. Each original joint order and PPO alternative was run eight times from the identical pre-turn state. A strict repeat means the same order won more often in both groups of four independent simulator draws. Counts are descriptive and give each sampled board equal weight.

| Subset | Boards | All eight outcomes identical between orders | Same strict winner in both halves | Opposite strict winners | At least one tied half |
|---|---:|---:|---:|---:|---:|
| All disagreements | 59 | 38 | 6 | 2 | 51 |
| One allied command changed | 47 | 28 | 6 | 2 | 39 |
| Both allied commands changed | 12 | 10 | 0 | 0 | 12 |

Examples use the earliest locked fixture with a repeated strict win in each direction. The two blocks show PPO minus search in win-rate points. Wins out of eight use the fixed continuation after the first joint order.

| Our team / opposing team | Opponent and turn | Search order | PPO order | Search / PPO wins | First / second block | Transformer accepted PPO |
|---|---|---|---|---:|---:|---|
| MB556 / MB198 | champion-bc-reply, turn 4 | move freezedry 2, switch Incineroar | move freezedry 2, move protect | 5 / 8 | +50 / +25 | False |
| MB215 / MB190 | champion-heuristic, turn 1 | move earthpower 1, move powerwhip 2 | move spikyshield, move powerwhip 2 | 7 / 4 | -25 / -50 | False |

[All sampled boards and exact per-draw pairs](repeatability.json) · [Full-game comparison](README.md)
