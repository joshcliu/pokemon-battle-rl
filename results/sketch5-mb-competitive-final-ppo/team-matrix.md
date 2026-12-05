# Team matrix for the final-choice PPO experiment

The first two digits identify the leads and the final two identify the reserves in six-mon roster order. Each policy plays both directions with identical previews, seats and battle random seeds.

| Checkpoint | Opponent | Rosters A ↔ B | A's game, our four / their four | B's game, our four / their four | Seats and RNG |
|---:|---|---|---|---|---|
| 2 | released-bc | MB421 ↔ MB215 | 2316 / 6215 | 6215 / 2613 | p1 1524800000 / p2 1524800001 |
| 2 | released-bc | MB172 ↔ MB73 | 1346 / 4623 | 6324 / 2145 | p2 1524800033 / p1 1524800034 |
| 2 | independent-ppo | MB444 ↔ MB562 | 3615 / 1324 | 5314 / 2345 | p1 1524800066 / p2 1524800067 |
| 2 | independent-ppo | MB73 ↔ MB29 | 3425 / 4315 | 2316 / 4326 | p2 1524800099 / p1 1524800100 |
| 2 | round2-reference | MB508 ↔ MB539 | 3416 / 4326 | 4326 / 4523 | p1 1524800132 / p2 1524800133 |
| 2 | round2-reference | MB390 ↔ MB187 | 6413 / 2345 | 4356 / 4213 | p2 1524800165 / p1 1524800166 |
| 2 | champion-heuristic | MB215 ↔ MB351 | 6143 / 4216 | 2416 / 6215 | p1 1524800198 / p2 1524800199 |
| 2 | champion-heuristic | MB241 ↔ MB444 | 2315 / 3215 | 5316 / 3215 | p2 1524800231 / p1 1524800232 |
| 2 | champion-heuristic | MB215 ↔ MB313 | 2615 / 2356 | 4356 / 2613 | p1 1524800264 / p2 1524800265 |
| 2 | champion-heuristic | MB306 ↔ MB445 | 1426 / 2613 | 5346 / 1425 | p2 1524800297 / p1 1524800298 |
| 2 | champion-heuristic | MB241 ↔ MB187 | 3425 / 2436 | 5314 / 3625 | p1 1524800330 / p2 1524800331 |
| 2 | champion-bc-reply | MB129 ↔ MB245 | 6435 / 6435 | 4632 / 6245 | p2 1524800363 / p1 1524800364 |
| 2 | champion-bc-reply | MB19 ↔ MB361 | 4625 / 4256 | 4256 / 3425 | p1 1524800396 / p2 1524800397 |
| 2 | champion-bc-reply | MB427 ↔ MB27 | 6425 / 4326 | 3426 / 4615 | p2 1524800429 / p1 1524800430 |
| 2 | champion-bc-reply | MB306 ↔ MB129 | 1345 / 4635 | 6435 / 1426 | p1 1524800462 / p2 1524800463 |
| 2 | champion-bc-reply | MB314 ↔ MB339 | 1354 / 4326 | 2356 / 1345 | p2 1524800495 / p1 1524800496 |
| 3 | released-bc | MB29 ↔ MB306 | 5234 / 1426 | 1456 / 6234 | p2 1524800528 / p1 1524800529 |
| 3 | released-bc | MB129 ↔ MB427 | 4635 / 4615 | 2614 / 4213 | p1 1524800561 / p2 1524800562 |
| 3 | independent-ppo | MB215 ↔ MB482 | 6421 / 2416 | 6214 / 6214 | p2 1524800594 / p1 1524800595 |
| 3 | independent-ppo | MB440 ↔ MB438 | 2416 / 2345 | 4352 / 2136 | p1 1524800627 / p2 1524800628 |
| 3 | round2-reference | MB381 ↔ MB393 | 4126 / 2456 | 4236 / 2456 | p2 1524800660 / p1 1524800661 |
| 3 | round2-reference | MB462 ↔ MB215 | 4326 / 6312 | 6312 / 3426 | p1 1524800693 / p2 1524800694 |
| 3 | champion-heuristic | MB339 ↔ MB215 | 4326 / 6213 | 2613 / 6423 | p2 1524800726 / p1 1524800727 |
| 3 | champion-heuristic | MB226 ↔ MB109 | 5423 / 6234 | 6123 / 4312 | p1 1524800759 / p2 1524800760 |
| 3 | champion-heuristic | MB109 ↔ MB79 | 3612 / 1356 | 4356 / 6312 | p2 1524800792 / p1 1524800793 |
| 3 | champion-heuristic | MB129 ↔ MB190 | 1345 / 5234 | 6315 / 4135 | p1 1524800825 / p2 1524800826 |
| 3 | champion-heuristic | MB445 ↔ MB4 | 2356 / 1325 | 1325 / 2456 | p2 1524800858 / p1 1524800859 |
| 3 | champion-bc-reply | MB351 ↔ MB4 | 2316 / 3415 | 1354 / 2413 | p1 1524800891 / p2 1524800892 |
| 3 | champion-bc-reply | MB190 ↔ MB351 | 4326 / 5324 | 5346 / 5324 | p2 1524800924 / p1 1524800925 |
| 3 | champion-bc-reply | MB241 ↔ MB463 | 3214 / 1326 | 1423 / 2314 | p1 1524800957 / p2 1524800958 |
| 3 | champion-bc-reply | MB79 ↔ MB244 | 4153 / 1236 | 1236 / 4356 | p2 1524800990 / p1 1524800991 |
| 3 | champion-bc-reply | MB29 ↔ MB129 | 4236 / 2356 | 2356 / 6213 | p1 1524801023 / p2 1524801024 |
| 4 | released-bc | MB556 ↔ MB351 | 4126 / 4326 | 4352 / 4325 | p1 1524801056 / p2 1524801057 |
| 4 | released-bc | MB313 ↔ MB318 | 6235 / 3215 | 1246 / 6235 | p2 1524801089 / p1 1524801090 |
| 4 | independent-ppo | MB381 ↔ MB482 | 2456 / 6145 | 6145 / 4256 | p1 1524801122 / p2 1524801123 |
| 4 | independent-ppo | MB10 ↔ MB361 | 2135 / 2415 | 2435 / 2135 | p2 1524801155 / p1 1524801156 |
| 4 | round2-reference | MB287 ↔ MB187 | 6325 / 6523 | 5324 / 2354 | p1 1524801188 / p2 1524801189 |
| 4 | round2-reference | MB128 ↔ MB471 | 2346 / 2543 | 2356 / 2345 | p2 1524801221 / p1 1524801222 |
| 4 | champion-heuristic | MB560 ↔ MB244 | 5412 / 4253 | 1623 / 5321 | p1 1524801254 / p2 1524801255 |
| 4 | champion-heuristic | MB444 ↔ MB343 | 5316 / 3156 | 6354 / 5312 | p2 1524801287 / p1 1524801288 |
| 4 | champion-heuristic | MB79 ↔ MB190 | 4356 / 2345 | 4326 / 4356 | p1 1524801320 / p2 1524801321 |
| 4 | champion-heuristic | MB438 ↔ MB36 | 6423 / 4315 | 2314 / 4325 | p2 1524801353 / p1 1524801354 |
| 4 | champion-heuristic | MB482 ↔ MB109 | 2614 / 6324 | 4623 / 2614 | p1 1524801386 / p2 1524801387 |
| 4 | champion-bc-reply | MB129 ↔ MB352 | 4315 / 2513 | 2635 / 2413 | p2 1524801419 / p1 1524801420 |
| 4 | champion-bc-reply | MB313 ↔ MB245 | 1245 / 4213 | 4213 / 4125 | p1 1524801452 / p2 1524801453 |
| 4 | champion-bc-reply | MB440 ↔ MB128 | 6534 / 2456 | 4256 / 6234 | p2 1524801485 / p1 1524801486 |
| 4 | champion-bc-reply | MB129 ↔ MB4 | 4213 / 4325 | 4325 / 6245 | p1 1524801518 / p2 1524801519 |
| 4 | champion-bc-reply | MB352 ↔ MB560 | 2634 / 2413 | 4326 / 2416 | p2 1524801551 / p1 1524801552 |
| 5 | released-bc | MB36 ↔ MB109 | 4213 / 6124 | 6124 / 3142 | p2 1524801584 / p1 1524801585 |
| 5 | released-bc | MB241 ↔ MB73 | 2314 / 4326 | 4312 / 4236 | p1 1524801617 / p2 1524801618 |
| 5 | independent-ppo | MB173 ↔ MB36 | 6325 / 2314 | 2314 / 4326 | p2 1524801650 / p1 1524801651 |
| 5 | independent-ppo | MB36 ↔ MB428 | 1436 / 6312 | 3126 / 1324 | p1 1524801683 / p2 1524801684 |
| 5 | round2-reference | MB339 ↔ MB560 | 4326 / 5312 | 5136 / 4326 | p2 1524801716 / p1 1524801717 |
| 5 | round2-reference | MB462 ↔ MB19 | 5146 / 2354 | 2456 / 5324 | p1 1524801749 / p2 1524801750 |
| 5 | champion-heuristic | MB29 ↔ MB79 | 6312 / 3456 | 4356 / 6235 | p2 1524801782 / p1 1524801783 |
| 5 | champion-heuristic | MB109 ↔ MB173 | 6215 / 2456 | 2356 / 6324 | p1 1524801815 / p2 1524801816 |
| 5 | champion-heuristic | MB508 ↔ MB381 | 1426 / 2456 | 2456 / 1426 | p2 1524801848 / p1 1524801849 |
| 5 | champion-heuristic | MB440 ↔ MB79 | 4136 / 2345 | 3245 / 6432 | p1 1524801881 / p2 1524801882 |
| 5 | champion-heuristic | MB463 ↔ MB29 | 1326 / 6253 | 6234 / 1326 | p2 1524801914 / p1 1524801915 |
| 5 | champion-bc-reply | MB108 ↔ MB361 | 1326 / 4612 | 4612 / 1325 | p1 1524801947 / p2 1524801948 |
| 5 | champion-bc-reply | MB226 ↔ MB562 | 2345 / 3425 | 3245 / 3154 | p2 1524801980 / p1 1524801981 |
| 5 | champion-bc-reply | MB323 ↔ MB471 | 4613 / 4316 | 4316 / 6435 | p1 1524802013 / p2 1524802014 |
| 5 | champion-bc-reply | MB339 ↔ MB79 | 2146 / 4356 | 4356 / 2436 | p2 1524802046 / p1 1524802047 |
| 5 | champion-bc-reply | MB428 ↔ MB421 | 6435 / 4635 | 4635 / 6123 | p1 1524802079 / p2 1524802080 |

| Team | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| MB10 | Floette-Eternal (F) | Sneasler | Incineroar | Sinistcha | Rotom-Wash | Metagross |
| MB108 | Raichu | Whimsicott | Garchomp | Incineroar | Kingambit | Sylveon |
| MB109 | Swampert-Mega | Pelipper | Basculegion (M) | Archaludon | Sinistcha-Masterpiece | Grimmsnarl (M) |
| MB128 | Vileplume | Kangaskhan | Farigiraf | Torkoal | Basculegion | Kommo-o |
| MB129 | Pyroar-Mega | Whimsicott | Ninetales | Farigiraf | Basculegion (M) | Floette-Mega (F) |
| MB172 | Raichu | Sableye | Pelipper | Archaludon | Sinistcha | Sneasler |
| MB173 | Whimsicott | Staraptor | Garchomp | Incineroar | Sinistcha | Glimmora |
| MB187 | Whimsicott | Incineroar | Floette-Eternal (F) | Farigiraf | Garchomp | Basculegion (M) |
| MB19 | Eelektross | Grimmsnarl (M) | Gholdengo | Sneasler | Aerodactyl | Kingambit |
| MB190 | Blaziken | Dragonite | Kingambit | Gholdengo | Ninetales-Alola | Basculegion (M) |
| MB215 | Delphox | Glimmora | Tsareena (F) | Whimsicott | Tinkaton (F) | Milotic |
| MB226 | Metagross | Eelektross | Grimmsnarl (M) | Maushold-Four | Annihilape | Gardevoir |
| MB241 | Staraptor | Grimmsnarl (M) | Venusaur | Sylveon | Pyroar | Ninetales |
| MB244 | Froslass (F) | Kingambit | Sinistcha | Blaziken | Basculegion (M) | Sneasler |
| MB245 | Pelipper | Swampert | Archaludon | Incineroar | Whimsicott | Staraptor |
| MB27 | Swampert | Basculegion (M) | Floette-Eternal (F) | Pelipper | Sinistcha | Archaludon |
| MB287 | Whimsicott | Charizard | Incineroar | Basculegion (M) | Mawile | Farigiraf |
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
| MB36 | Dragalge | Grimmsnarl (M) | Incineroar | Sinistcha | Eelektross | Hydreigon |
| MB361 | Charizard-Mega-Y | Glimmora-Mega | Kingambit | Mamoswine | Basculegion (M) | Whimsicott |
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
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB463 | Malamar | Whimsicott | Audino | Dragapult | Chandelure | Overqwil |
| MB471 | Maushold-Four | Blastoise | Sinistcha | Whimsicott | Kingambit | Basculegion |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB508 | Metagross | Incineroar (M) | Sinistcha | Tyranitar (F) | Excadrill (F) | Dragonite (M) |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB560 | Archaludon | Sneasler | Starmie | Kingambit | Pelipper | Sinistcha |
| MB562 | Tyranitar (M) | Excadrill (F) | Staraptor (F) | Milotic (F) | Gholdengo | Sinistcha-Masterpiece |
| MB73 | Swampert | Pelipper | Basculegion (M) | Archaludon | Sylveon | Sinistcha |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

[All training and validation matchups and selected fours](boards.json) · [Frozen league assignments](../sketch5-mb-contextual-reply-learning/team-matrices.json)
