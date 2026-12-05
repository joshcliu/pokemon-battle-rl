# Whose follow-up moves help?

All four planners played the same 64 full games against released BC on Sketch5. We reused both corrected endpoint arms and ran 128 new hybrid games. The actual team picker, battle actor, root candidate orders, opening world draws and checkpoint seeds were matched across all four arms.

| Our simulated policy | Simulated opponent | Wins | Median searched decision |
|---|---|---:|---:|
| Heuristic | Heuristic | 51/64 | 0.73 s |
| Carol round 2 | Heuristic | 49/64 | 2.55 s |
| Heuristic | Released BC | 53/64 | 2.51 s |
| Carol round 2 | Released BC | 49/64 | 4.19 s |

Intervals are paired 95% bootstrap intervals over eight roster pairs, conditional on four checkpoint seeds. Positive differences favor adding the specified neural policy.

| Change inside simulated turns two and three | Score difference | 95% interval |
|---|---:|---:|
| Carol with heuristic rival | -3.1 pp | -15.6 to +9.4 pp |
| Carol with BC rival | -6.2 pp | -14.1 to +1.6 pp |
| BC with heuristic learner | +3.1 pp | -7.8 to +14.1 pp |
| BC with Carol | +0.0 pp | -7.8 to +6.2 pp |
| Carol average | -4.7 pp | -10.9 to +1.6 pp |
| BC average | +1.6 pp | -3.9 to +7.0 pp |
| interaction | -3.1 pp | -20.3 to +10.9 pp |

The highest score came from changing only the simulated opponent to BC, with two extra wins over heuristic search. The paired interval includes zero. Adding Carol’s actor to that configuration cost four wins. This makes BC opponent modeling a candidate for broader evaluation, with full heuristic search as the speed baseline.


## First disagreement in the 12 win reversals

The recorded histories match up to each decision, with timestamp metadata removed. Each alternative was rescored against exactly the same candidates and immediate leaves. The last column gives the result after forcing the neural planner’s first differing command and then resuming heuristic search for the rest of the game. Commands list the left and right Pokémon’s choices in order. Positive target indices 1 and 2 denote the opposing left and right slots.

| Our roster → BC roster | Seed / turn | Our active pair | Heuristic → neural command | Neural full game | Single change |
|---|---:|---|---|---:|---:|
| MB550 → MB264 | 2 / 1 | Toxapex, Mamoswine | move toxic 1, move highhorsepower 2 → move toxic 1, move protect | loss | win |
| MB464 → MB242 | 2 / 2 | Farigiraf, Sneasler | move psychic 2, switch Blastoise → move psychic 1, move closecombat 2 | win | win |
| MB242 → MB464 | 2 / 2 | Aerodactyl, Incineroar | move rockslide, move throatchop 1 → move rockslide, move throatchop 2 | win | win |
| MB550 → MB264 | 3 / 2 | Toxapex, Mamoswine | move infestation 2, move iceshard 2 → move infestation 1, move highhorsepower 2 | loss | loss |
| MB23 → MB15 | 4 / 1 | Blaziken, Floette | move heatwave, move dazzlinggleam mega → move aurasphere 1, move moonblast mega 1 | loss | win |
| MB299 → MB2 | 4 / 2 | Farigiraf, Gardevoir | move hypervoice, move hypervoice mega → move hypervoice, move protect mega | loss | loss |
| MB550 → MB264 | 4 / 1 | Toxapex, Mamoswine | move toxic 1, move rockslide → move toxic 2, move rockslide | win | win |
| MB39 → MB289 | 4 / 3 | Staraptor, Gholdengo | move closecombat 2, move makeitrain → move closecombat 1, move makeitrain | win | win |
| MB23 → MB15 | 5 / 2 | Sinistcha, Blaziken | move matchagotcha, move heatwave → move ragepowder, move heatwave | win | win |
| MB550 → MB264 | 5 / 2 | Toxapex, Sylveon | switch Corviknight, move yawn 2 → move infestation 1, move hypervoice | loss | loss |
| MB458 → MB439 | 5 / 6 | Froslass, Excadrill | move protect mega, move highhorsepower 1 → move blizzard mega, move highhorsepower 1 | loss | loss |
| MB439 → MB458 | 5 / 3 | Blastoise, Primarina | move protect, move moonblast 1 → move protect, move moonblast 2 | loss | loss |

The first different action came on turn one in 3/12 cases. The single-command intervention reproduced the neural outcome in 10/12. Each result is one seeded continuation. These 12 were selected because the endpoints disagreed on the winner.

## Exact team and seed matrix

Each row played both directions, once per checkpoint seed 2–5, with native BC preview on both sides. Columns give full-game wins.

| A ↔ B | Both heuristics | Carol only | BC only | Both neural |
|---|---:|---:|---:|---:|
| MB23 ↔ MB15 | 6/8 | 8/8 | 8/8 | 6/8 |
| MB2 ↔ MB299 | 6/8 | 5/8 | 6/8 | 5/8 |
| MB264 ↔ MB550 | 7/8 | 5/8 | 6/8 | 5/8 |
| MB369 ↔ MB249 | 6/8 | 6/8 | 6/8 | 6/8 |
| MB289 ↔ MB39 | 4/8 | 5/8 | 6/8 | 5/8 |
| MB464 ↔ MB242 | 6/8 | 7/8 | 7/8 | 8/8 |
| MB204 ↔ MB573 | 8/8 | 7/8 | 8/8 | 8/8 |
| MB458 ↔ MB439 | 8/8 | 6/8 | 6/8 | 6/8 |

| Seed | Both heuristics | Carol only | BC only | Both neural |
|---|---:|---:|---:|---:|
| 2 | 12/16 | 11/16 | 15/16 | 13/16 |
| 3 | 14/16 | 11/16 | 14/16 | 13/16 |
| 4 | 13/16 | 14/16 | 13/16 | 13/16 |
| 5 | 12/16 | 13/16 | 11/16 | 10/16 |

## Two decisions worth watching

On MB23 against MB15, seed 5, Sinistcha used Rage Powder on turn two. Both Metagross’s Iron Head and Pelipper’s Weather Ball went into Sinistcha. Blaziken survived, and the single changed command turned the heuristic continuation into a win. In the other replay Sinistcha attacked and Blaziken fainted.

On MB439 against MB458, seed 5, Blastoise protected in both replays. Primarina could KO Tyranitar with Moonblast. The BC-only and fully neural searches targeted Sneasler instead, leaving both opposing Pokémon alive. Forcing that one target change and then resuming heuristic search turned the win into a loss. These two cases motivate separate redirection and target-selection tests on new positions.

[Protocol](protocol.md) · [Full game results](games.jsonl) · [First-decision scores and events](first-disagreements.jsonl) · [24 replay traces](replays.jsonl.gz)
