# What happens when the chooser overrides search?

Both players used the identical separately trained proposer. For every fixture on which changing the chooser changed the outcome, the simulator reproduced both complete original transcripts. A third replay used just the first learned override and then handed every subsequent decision to the search player. These are interventions on the recorded random seeds.

| Change when learned chooser plays all turns | Fixtures | First override alone reproduced the final result |
|---|---:|---:|
| Worsened | 31 | 16 |
| Improved | 8 | 6 |

The examples are the first fixture in each direction where a single change alone reproduced the final result, if available.

| Our six / their six | Opponent, turn | Search order | Learned order | Search / first change only / full chooser |
|---|---|---|---|---:|
| MB313 / MB343 | champion-heuristic, turn 1 | move sludgebomb mega 2, move protect | move protect mega, move protect | 1 / 0 / 0 |
| MB241 / MB457 | released-bc, turn 1 | move partingshot 2, move earthpower 2 | move partingshot 1, switch Staraptor | 0 / 1 / 1 |

[Every replay intervention and original lineups](first-override.json) · [Exact team matrix](team-matrix.md)
