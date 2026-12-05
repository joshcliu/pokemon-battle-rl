# Should the final joint PPO policy average the active slots?

Each of the four seed-specific actors played the same 128 fixtures from native preview. For the two new policies we mapped the same three physical joint orders into the equivalent active-slot representations, scored them with the original PPO checkpoint, and averaged their probabilities. The number of battle simulations was fixed.

| Player | Full-game score | Change vs native shared PPO, points [paired 95%] | Different final orders / decisions | Any coordinate disagreement | Unsupported mappings |
|---|---:|---:|---:|---:|---:|
| Slot-averaged search | 69.96% | — | — | — | — |
| Original shared PPO | 69.79% | — | — | — | — |
| Average allied slots | 70.60% | +0.81 [+0.00, +2.44] | 8 / 965 | 20 | 0 |
| Average allied and opposing slots | 71.42% | +1.62 [+0.00, +4.06] | 35 / 986 | 73 | 0 |

Selected for the frozen league: symmetricfinalorderppo.

Frozen league score: 66.54%.

[Protocol](protocol.md) · [Exact team and four matrix](../sketch5-mb-terminal-override/team-matrix.md) · [Full paired results](selection.json) · [League verification](verified.json)
