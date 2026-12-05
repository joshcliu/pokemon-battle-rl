# First different commands for PPO with opponent prediction against the terminal-PPO control

Each comparison starts from the same native team preview against the same frozen opponent. We selected the first fixture in locked order in each direction of outcome change. Both complete action transcripts matched the recorded game digests.

## MB501 vs MB562 against released-bc

Seed 2, simulator seed 1456600000, seat p1. There were 15 fixtures with this direction of outcome change.
After 3 identical allied commands, terminal PPO issued `move rockslide mega, switch Dragonite` on turn 3. PPO with opponent prediction issued `move playrough mega 1, switch Dragonite` from the identical public board.
The final scores were 0 and 1, respectively. Later decisions could also affect the outcome.

## MB287 vs MB4 against independent-ppo

Seed 2, simulator seed 1456600086, seat p1. There were 9 fixtures with this direction of outcome change.
After 6 identical allied commands, terminal PPO issued `move encore 1, move solarbeam 1` on turn 5. PPO with opponent prediction issued `move moonblast 1, move solarbeam 1` from the identical public board.
The final scores were 1 and 0, respectively. Later decisions could also affect the outcome.

[Both complete move histories and public opposing events](forecast-differences.json) · [All matched games](selection.json)
