# What changed in wins and losses against the search champions?

For each policy family, take the first champion fixture in stored order that it improved and the first that it worsened. Both complete battle transcripts reproduced exactly. A third run plays only the first changed joint order and then returns control to the incumbent. All three start with the same lineups, seat and game randomness.

| Policy | Our team vs foe | Seed, opponent, turn | Incumbent order | Challenger order | Incumbent / one changed turn / challenger |
|---|---|---|---|---|---|
| uniformfinalppo | MB215 vs MB339 | 3, champion-heuristic, 1 | move sludgewave, move muddywater | switch Tsareena, move muddywater | loss / win / win |
| uniformfinalppo | MB306 vs MB129 | 2, champion-bc-reply, 5 | move shadowball 2, move doubleedge 1 | move shadowball 2, move protect | win / loss / loss |
| symmetricbattleppo | MB19 vs MB361 | 2, champion-bc-reply, 1 | move closecombat 1, move suckerpunch 2 | move closecombat 1, switch Aerodactyl | loss / win / win |
| symmetricbattleppo | MB445 vs MB306 | 2, champion-heuristic, 1 | move earthpower 1, switch Garchomp | move protect, move darkestlariat 1 | win / win / loss |

These are selected examples at individual random seeds. Returning to the incumbent tests the intervention within that particular continuation. The five-opponent win-rate comparisons use every fixture.

[Board HP, native fours, commands, replay hashes and simulator seeds](matched-replays.json) · [Exact selection team matrix](team-matrix.md)
