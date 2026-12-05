# Which teams and lineups did the joint policies actually play?

The 128 full games cover 64 distinct roster pairs and 53 tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.

A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.

| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |
|---:|---|---|---|---|---|---|
| 2 | released-bc | MB19 ↔ MB339 | 5426 / 4236 | 4321 / 5236 | p1, 1891870000 | p2, 1891870001 |
| 2 | released-bc | MB173 ↔ MB440 | 6314 / 6314 | 6413 / 6324 | p2, 1891870037 | p1, 1891870038 |
| 2 | independent-ppo | MB444 ↔ MB109 | 3615 / 6135 | 1634 / 4356 | p1, 1891870074 | p2, 1891870075 |
| 2 | independent-ppo | MB198 ↔ MB444 | 3645 / 5316 | 5213 / 1634 | p2, 1891870111 | p1, 1891870112 |
| 2 | round2-reference | MB314 ↔ MB241 | 1325 / 2314 | 2314 / 2345 | p1, 1891870148 | p2, 1891870149 |
| 2 | round2-reference | MB482 ↔ MB216 | 2156 / 5246 | 2346 / 2156 | p2, 1891870185 | p1, 1891870186 |
| 2 | champion-heuristic | MB313 ↔ MB19 | 2653 / 5236 | 5326 / 2156 | p1, 1891870222 | p2, 1891870223 |
| 2 | champion-heuristic | MB226 ↔ MB539 | 3456 / 4326 | 4635 / 3425 | p2, 1891870259 | p1, 1891870260 |
| 2 | champion-heuristic | MB560 ↔ MB390 | 4213 / 6412 | 2416 / 4213 | p1, 1891870296 | p2, 1891870297 |
| 2 | champion-heuristic | MB323 ↔ MB444 | 4236 / 3615 | 2315 / 6435 | p2, 1891870333 | p1, 1891870334 |
| 2 | champion-heuristic | MB462 ↔ MB313 | 1326 / 6435 | 4623 / 3156 | p1, 1891870370 | p2, 1891870371 |
| 2 | champion-bc-reply | MB352 ↔ MB508 | 2513 / 4215 | 4256 / 5216 | p2, 1891870407 | p1, 1891870408 |
| 2 | champion-bc-reply | MB4 ↔ MB339 | 2346 / 2316 | 2436 / 3245 | p1, 1891870444 | p2, 1891870445 |
| 2 | champion-bc-reply | MB241 ↔ MB244 | 2354 / 4623 | 6435 / 5326 | p2, 1891870481 | p1, 1891870482 |
| 2 | champion-bc-reply | MB318 ↔ MB343 | 1523 / 3214 | 6315 / 1425 | p1, 1891870518 | p2, 1891870519 |
| 2 | champion-bc-reply | MB438 ↔ MB216 | 2346 / 2436 | 5463 / 3246 | p2, 1891870555 | p1, 1891870556 |
| 3 | released-bc | MB51 ↔ MB352 | 2345 / 2634 | 2635 / 2435 | p2, 1891870592 | p1, 1891870593 |
| 3 | released-bc | MB482 ↔ MB539 | 2615 / 6415 | 6415 / 6145 | p1, 1891870629 | p2, 1891870630 |
| 3 | independent-ppo | MB314 ↔ MB445 | 1326 / 5326 | 5316 / 1236 | p2, 1891870666 | p1, 1891870667 |
| 3 | independent-ppo | MB187 ↔ MB539 | 4536 / 4326 | 4623 / 2356 | p1, 1891870703 | p2, 1891870704 |
| 3 | round2-reference | MB27 ↔ MB190 | 4326 / 4316 | 3256 / 4326 | p2, 1891870740 | p1, 1891870741 |
| 3 | round2-reference | MB562 ↔ MB508 | 3425 / 6453 | 4653 / 4325 | p1, 1891870777 | p2, 1891870778 |
| 3 | champion-heuristic | MB390 ↔ MB4 | 4253 / 4215 | 6213 / 4315 | p2, 1891870814 | p1, 1891870815 |
| 3 | champion-heuristic | MB486 ↔ MB198 | 4356 / 3146 | 4325 / 4356 | p1, 1891870851 | p2, 1891870852 |
| 3 | champion-heuristic | MB244 ↔ MB486 | 4653 / 4612 | 3642 / 4625 | p2, 1891870888 | p1, 1891870889 |
| 3 | champion-heuristic | MB190 ↔ MB471 | 3214 / 2315 | 4216 / 1345 | p1, 1891870925 | p2, 1891870926 |
| 3 | champion-heuristic | MB245 ↔ MB216 | 2635 / 4516 | 4635 / 5613 | p2, 1891870962 | p1, 1891870963 |
| 3 | champion-bc-reply | MB323 ↔ MB215 | 6431 / 2316 | 2316 / 4236 | p1, 1891870999 | p2, 1891871000 |
| 3 | champion-bc-reply | MB51 ↔ MB440 | 2346 / 3126 | 5134 / 2416 | p2, 1891871036 | p1, 1891871037 |
| 3 | champion-bc-reply | MB427 ↔ MB173 | 2613 / 6325 | 4326 / 4615 | p1, 1891871073 | p2, 1891871074 |
| 3 | champion-bc-reply | MB351 ↔ MB444 | 4236 / 2316 | 1345 / 4236 | p2, 1891871110 | p1, 1891871111 |
| 3 | champion-bc-reply | MB108 ↔ MB51 | 5216 / 2613 | 2314 / 5412 | p1, 1891871147 | p2, 1891871148 |
| 4 | released-bc | MB306 ↔ MB108 | 1456 / 3415 | 4135 / 1456 | p1, 1891871184 | p2, 1891871185 |
| 4 | released-bc | MB361 ↔ MB51 | 6243 / 2456 | 2154 / 2456 | p2, 1891871221 | p1, 1891871222 |
| 4 | independent-ppo | MB241 ↔ MB108 | 5243 / 5314 | 4315 / 3214 | p1, 1891871258 | p2, 1891871259 |
| 4 | independent-ppo | MB109 ↔ MB421 | 6214 / 6435 | 6345 / 6324 | p2, 1891871295 | p1, 1891871296 |
| 4 | round2-reference | MB51 ↔ MB165 | 2543 / 2153 | 1256 / 6243 | p1, 1891871332 | p2, 1891871333 |
| 4 | round2-reference | MB562 ↔ MB361 | 4325 / 4316 | 4316 / 2456 | p2, 1891871369 | p1, 1891871370 |
| 4 | champion-heuristic | MB362 ↔ MB421 | 4326 / 6423 | 6314 / 4326 | p1, 1891871406 | p2, 1891871407 |
| 4 | champion-heuristic | MB482 ↔ MB187 | 2615 / 2356 | 3456 / 2613 | p2, 1891871443 | p1, 1891871444 |
| 4 | champion-heuristic | MB352 ↔ MB438 | 2456 / 2345 | 6123 / 2456 | p1, 1891871480 | p2, 1891871481 |
| 4 | champion-heuristic | MB215 ↔ MB343 | 6312 / 2316 | 6314 / 6324 | p2, 1891871517 | p1, 1891871518 |
| 4 | champion-heuristic | MB108 ↔ MB216 | 1356 / 4326 | 5426 / 1356 | p1, 1891871554 | p2, 1891871555 |
| 4 | champion-bc-reply | MB508 ↔ MB128 | 4256 / 2345 | 2345 / 4315 | p2, 1891871591 | p1, 1891871592 |
| 4 | champion-bc-reply | MB187 ↔ MB198 | 2314 / 3645 | 3645 / 3426 | p1, 1891871628 | p2, 1891871629 |
| 4 | champion-bc-reply | MB352 ↔ MB216 | 2635 / 2643 | 3426 / 2635 | p2, 1891871665 | p1, 1891871666 |
| 4 | champion-bc-reply | MB462 ↔ MB79 | 4325 / 4356 | 4356 / 2346 | p1, 1891871702 | p2, 1891871703 |
| 4 | champion-bc-reply | MB172 ↔ MB444 | 6134 / 6314 | 6325 / 6123 | p2, 1891871739 | p1, 1891871740 |
| 5 | released-bc | MB165 ↔ MB244 | 1245 / 4256 | 2456 / 2156 | p2, 1891871776 | p1, 1891871777 |
| 5 | released-bc | MB486 ↔ MB421 | 4325 / 2346 | 2613 / 4326 | p1, 1891871813 | p2, 1891871814 |
| 5 | independent-ppo | MB29 ↔ MB226 | 6123 / 3145 | 3415 / 5613 | p2, 1891871850 | p1, 1891871851 |
| 5 | independent-ppo | MB427 ↔ MB508 | 2615 / 2416 | 6452 / 6425 | p1, 1891871887 | p2, 1891871888 |
| 5 | round2-reference | MB187 ↔ MB323 | 2346 / 4635 | 2436 / 3246 | p2, 1891871924 | p1, 1891871925 |
| 5 | round2-reference | MB198 ↔ MB352 | 4236 / 2436 | 2634 / 3426 | p1, 1891871961 | p2, 1891871962 |
| 5 | champion-heuristic | MB313 ↔ MB241 | 2316 / 2356 | 2315 / 2635 | p2, 1891871998 | p1, 1891871999 |
| 5 | champion-heuristic | MB390 ↔ MB109 | 4126 / 1634 | 4136 / 2136 | p1, 1891872035 | p2, 1891872036 |
| 5 | champion-heuristic | MB393 ↔ MB556 | 2364 / 2416 | 4216 / 2346 | p2, 1891872072 | p1, 1891872073 |
| 5 | champion-heuristic | MB428 ↔ MB73 | 3215 / 4326 | 4623 / 6312 | p1, 1891872109 | p2, 1891872110 |
| 5 | champion-heuristic | MB427 ↔ MB29 | 4325 / 2136 | 1324 / 4326 | p2, 1891872146 | p1, 1891872147 |
| 5 | champion-bc-reply | MB381 ↔ MB73 | 2436 / 3214 | 2134 / 4236 | p1, 1891872183 | p2, 1891872184 |
| 5 | champion-bc-reply | MB216 ↔ MB457 | 2346 / 4135 | 1634 / 2346 | p2, 1891872220 | p1, 1891872221 |
| 5 | champion-bc-reply | MB109 ↔ MB29 | 6145 / 4326 | 2345 / 4625 | p1, 1891872257 | p2, 1891872258 |
| 5 | champion-bc-reply | MB560 ↔ MB173 | 2435 / 6215 | 6325 / 2435 | p2, 1891872294 | p1, 1891872295 |
| 5 | champion-bc-reply | MB172 ↔ MB128 | 2435 / 2346 | 2435 / 2435 | p1, 1891872331 | p2, 1891872332 |

## Roster slot key

| Team | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| MB108 | Raichu | Whimsicott | Garchomp | Incineroar | Kingambit | Sylveon |
| MB109 | Swampert-Mega | Pelipper | Basculegion (M) | Archaludon | Sinistcha-Masterpiece | Grimmsnarl (M) |
| MB128 | Vileplume | Kangaskhan | Farigiraf | Torkoal | Basculegion | Kommo-o |
| MB165 | Farigiraf | Staraptor | Torkoal | Vileplume | Mawile | Kingambit |
| MB172 | Raichu | Sableye | Pelipper | Archaludon | Sinistcha | Sneasler |
| MB173 | Whimsicott | Staraptor | Garchomp | Incineroar | Sinistcha | Glimmora |
| MB187 | Whimsicott | Incineroar | Floette-Eternal (F) | Farigiraf | Garchomp | Basculegion (M) |
| MB19 | Eelektross | Grimmsnarl (M) | Gholdengo | Sneasler | Aerodactyl | Kingambit |
| MB190 | Blaziken | Dragonite | Kingambit | Gholdengo | Ninetales-Alola | Basculegion (M) |
| MB198 | Whimsicott | Swampert | Pelipper | Archaludon | Basculegion | Floette-Eternal |
| MB215 | Delphox | Glimmora | Tsareena (F) | Whimsicott | Tinkaton (F) | Milotic |
| MB216 | Pelipper | Swampert | Archaludon | Politoed | Floette-Eternal (F) | Sinistcha |
| MB226 | Metagross | Eelektross | Grimmsnarl (M) | Maushold-Four | Annihilape | Gardevoir |
| MB241 | Staraptor | Grimmsnarl (M) | Venusaur | Sylveon | Pyroar | Ninetales |
| MB244 | Froslass (F) | Kingambit | Sinistcha | Blaziken | Basculegion (M) | Sneasler |
| MB245 | Pelipper | Swampert | Archaludon | Incineroar | Whimsicott | Staraptor |
| MB27 | Swampert | Basculegion (M) | Floette-Eternal (F) | Pelipper | Sinistcha | Archaludon |
| MB29 | Dragonite | Gyarados | Azumarill | Garchomp | Milotic | Politoed |
| MB306 | Gengar | Scrafty | Snorlax | Incineroar | Ninetales-Alola | Dragonite |
| MB313 | Staraptor | Houndstone | Tyranitar | Rotom-Wash | Excadrill | Venusaur |
| MB314 | Farigiraf | Incineroar | Sylveon | Blastoise | Kingambit | Drampa |
| MB318 | Raichu | Gholdengo | Whimsicott | Sinistcha | Kommo-o | Incineroar |
| MB323 | Meganium | Pelipper | Swampert | Sableye | Archaludon | Sneasler |
| MB339 | Lycanroc-Dusk | Hydreigon | Talonflame | Venusaur | Metagross | Primarina |
| MB343 | Weavile | Metagross | Blastoise | Sinistcha | Pelipper | Clefable |
| MB351 | Metagross | Hydreigon | Milotic | Lycanroc-Dusk | Talonflame | Venusaur |
| MB352 | Metagross | Sneasler | Ninetales-Alola | Snorlax | Toxapex | Dragonite |
| MB361 | Charizard-Mega-Y | Glimmora-Mega | Kingambit | Mamoswine | Basculegion (M) | Whimsicott |
| MB362 | Blastoise | Delphox | Incineroar | Sneasler | Sinistcha | Maushold-Four |
| MB381 | Scolipede | Raichu | Sinistcha | Weavile | Ceruledge | Milotic |
| MB390 | Milotic | Sinistcha | Delphox | Sneasler | Kingambit | Raichu-Mega-Y |
| MB393 | Floette-Eternal (F) | Sneasler | Kingambit | Basculegion (M) | Garchomp | Delphox |
| MB4 | Staraptor | Whimsicott | Glimmora | Kingambit | Basculegion (M) | Garchomp |
| MB421 | Mamoswine | Talonflame | Gholdengo | Sylveon | Sneasler | Raichu |
| MB427 | Pyroar | Aerodactyl | Torkoal | Venusaur | Farigiraf | Sylveon |
| MB428 | Farigiraf (F) | Torkoal (M) | Mawile (F) | Sneasler (M) | Blastoise (M) | Vivillon-Fancy (M) |
| MB438 | Aerodactyl (M) | Mawile (M) | Basculegion-F (F) | Kommo-o (F) | Torkoal (M) | Farigiraf (M) |
| MB440 | Malamar (M) | Maushold-Four | Mawile (F) | Sinistcha-Masterpiece | Whimsicott (M) | Incineroar (M) |
| MB444 | Charizard | Incineroar | Venusaur | Pelipper | Archaludon | Hydreigon |
| MB445 | Toxapex | Annihilape | Incineroar | Garchomp | Venusaur | Charizard |
| MB457 | Gengar | Incineroar | Archaludon | Politoed | Aerodactyl | Kingambit |
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB471 | Maushold-Four | Blastoise | Sinistcha | Whimsicott | Kingambit | Basculegion |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB486 | Garchomp | Venusaur | Incineroar | Charizard | Toxapex | Annihilape |
| MB508 | Metagross | Incineroar (M) | Sinistcha | Tyranitar (F) | Excadrill (F) | Dragonite (M) |
| MB51 | Aerodactyl | Blaziken | Garchomp | Metagross | Rotom-Wash | Sinistcha |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB560 | Archaludon | Sneasler | Starmie | Kingambit | Pelipper | Sinistcha |
| MB562 | Tyranitar (M) | Excadrill (F) | Staraptor (F) | Milotic (F) | Gholdengo | Sinistcha-Masterpiece |
| MB73 | Swampert | Pelipper | Basculegion (M) | Archaludon | Sylveon | Sinistcha |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

[Locked fixtures](inputs.json) · [Paired scores and replay hashes](selection.json) · [Study report](README.md)
