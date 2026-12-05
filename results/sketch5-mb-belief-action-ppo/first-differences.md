# The first different command in a paired PPO win and loss

Each comparison starts from the same native team preview against the same frozen opponent. We selected the first fixture in locked order in each direction of outcome change. Both complete action transcripts matched the recorded game digests.

## MB319 vs MB36 against champion-heuristic

Seed 2, simulator seed 1456600258, seat p1. There were 14 fixtures with this direction of outcome change.
After 0 identical allied commands, terminal PPO issued `move powergem 2, move fakeout mega 2` on turn 1. PPO with the forecast and paired returns issued `move sludgebomb 1, move fakeout mega 2` from the identical public board.
The final scores were 0 and 1, respectively. Later decisions could also affect the outcome.

## MB287 vs MB4 against independent-ppo

Seed 2, simulator seed 1456600086, seat p1. There were 14 fixtures with this direction of outcome change.
After 7 identical allied commands, terminal PPO issued `move encore 1, move heatwave` on turn 6. PPO with the forecast and paired returns issued `move moonblast 1, move solarbeam 1` from the identical public board.
The final scores were 1 and 0, respectively. Later decisions could also affect the outcome.

[Both complete move histories and public opposing events](first-differences.json) · [All matched games](selection.json)
