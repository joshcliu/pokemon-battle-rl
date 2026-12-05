# Which reciprocal games changed?

Across all 256 games, the trained final prior changed 13 of 1857 decisions with usable search and 1 of 437 decisions without it. The full PPO policy changed 2 terminal outcomes relative to the incumbent. Each row shows the first differing command on a shared board. Later play could diverge as well.

| Own vs opposing team | Opponent | Seed | Turn | Incumbent order | PPO order | Search available |
|---|---|---:|---:|---|---|---|
| MB440 vs MB19 | champion-bc-reply | 4 | 4 | switch Mawile, pass | switch Sinistcha, pass | No |
| MB51 vs MB173 | champion-bc-reply | 5 | 1 | move protect mega, move protect | move protect, move protect | Yes |

[Full paired turn logs and search scores](changed-games.json) · [All 256 paired results and selected fours](selection.json)
