# Which teams and lineups did the joint policies actually play?

The 128 full games cover 64 distinct roster pairs and 50 tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.

A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.

| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |
|---:|---|---|---|---|---|---|
| 2 | released-bc | MB314 ↔ MB323 | 1356 / 6415 | 6423 / 3156 | p1, 1945000000 | p2, 1945000001 |
| 2 | released-bc | MB128 ↔ MB29 | 6325 / 5316 | 5314 / 6324 | p2, 1945000037 | p1, 1945000038 |
| 2 | independent-ppo | MB313 ↔ MB4 | 5213 / 2315 | 2315 / 4215 | p1, 1945000074 | p2, 1945000075 |
| 2 | independent-ppo | MB172 ↔ MB393 | 1234 / 2314 | 4215 / 1234 | p2, 1945000111 | p1, 1945000112 |
| 2 | round2-reference | MB351 ↔ MB445 | 5234 / 2156 | 6135 / 2356 | p1, 1945000148 | p2, 1945000149 |
| 2 | round2-reference | MB73 ↔ MB79 | 2354 / 3425 | 3456 / 4321 | p2, 1945000185 | p1, 1945000186 |
| 2 | champion-heuristic | MB241 ↔ MB339 | 2356 / 6345 | 4362 / 5234 | p1, 1945000222 | p2, 1945000223 |
| 2 | champion-heuristic | MB438 ↔ MB129 | 1325 / 6345 | 6145 / 3125 | p2, 1945000259 | p1, 1945000260 |
| 2 | champion-heuristic | MB361 ↔ MB343 | 2346 / 2315 | 1354 / 4316 | p1, 1945000296 | p2, 1945000297 |
| 2 | champion-heuristic | MB323 ↔ MB463 | 6123 / 1234 | 1356 / 6125 | p2, 1945000333 | p1, 1945000334 |
| 2 | champion-heuristic | MB471 ↔ MB560 | 2314 / 2413 | 2413 / 2413 | p1, 1945000370 | p2, 1945000371 |
| 2 | champion-bc-reply | MB361 ↔ MB244 | 6413 / 2645 | 4625 / 6423 | p2, 1945000407 | p1, 1945000408 |
| 2 | champion-bc-reply | MB108 ↔ MB440 | 5316 / 3146 | 3642 / 4315 | p1, 1945000444 | p2, 1945000445 |
| 2 | champion-bc-reply | MB287 ↔ MB556 | 3246 / 1426 | 1246 / 3624 | p2, 1945000481 | p1, 1945000482 |
| 2 | champion-bc-reply | MB198 ↔ MB438 | 6345 / 2345 | 2345 / 2436 | p1, 1945000518 | p2, 1945000519 |
| 2 | champion-bc-reply | MB381 ↔ MB352 | 2456 / 2635 | 2634 / 4256 | p2, 1945000555 | p1, 1945000556 |
| 3 | released-bc | MB4 ↔ MB19 | 1346 / 4623 | 6325 / 2136 | p2, 1945000592 | p1, 1945000593 |
| 3 | released-bc | MB560 ↔ MB19 | 2435 / 2436 | 2316 / 4523 | p1, 1945000629 | p2, 1945000630 |
| 3 | independent-ppo | MB314 ↔ MB109 | 1325 / 4615 | 2354 / 1235 | p2, 1945000666 | p1, 1945000667 |
| 3 | independent-ppo | MB244 ↔ MB343 | 4263 / 3415 | 2354 / 4263 | p1, 1945000703 | p2, 1945000704 |
| 3 | round2-reference | MB556 ↔ MB29 | 1326 / 2146 | 2146 / 1426 | p2, 1945000740 | p1, 1945000741 |
| 3 | round2-reference | MB187 ↔ MB445 | 2354 / 6315 | 6315 / 5326 | p1, 1945000777 | p2, 1945000778 |
| 3 | champion-heuristic | MB108 ↔ MB323 | 1635 / 4236 | 6432 / 1634 | p2, 1945000814 | p1, 1945000815 |
| 3 | champion-heuristic | MB27 ↔ MB244 | 2346 / 6423 | 4236 / 3624 | p1, 1945000851 | p2, 1945000852 |
| 3 | champion-heuristic | MB351 ↔ MB19 | 5236 / 4123 | 4136 / 5326 | p2, 1945000888 | p1, 1945000889 |
| 3 | champion-heuristic | MB215 ↔ MB562 | 6215 / 3412 | 3425 / 6213 | p1, 1945000925 | p2, 1945000926 |
| 3 | champion-heuristic | MB287 ↔ MB482 | 2645 / 2416 | 6415 / 6245 | p2, 1945000962 | p1, 1945000963 |
| 3 | champion-bc-reply | MB393 ↔ MB482 | 4316 / 2146 | 2614 / 2645 | p1, 1945000999 | p2, 1945001000 |
| 3 | champion-bc-reply | MB10 ↔ MB244 | 6234 / 4256 | 2143 / 2136 | p2, 1945001036 | p1, 1945001037 |
| 3 | champion-bc-reply | MB244 ↔ MB323 | 1423 / 3126 | 3245 / 1423 | p1, 1945001073 | p2, 1945001074 |
| 3 | champion-bc-reply | MB508 ↔ MB428 | 6324 / 3412 | 5326 / 3645 | p2, 1945001110 | p1, 1945001111 |
| 3 | champion-bc-reply | MB79 ↔ MB108 | 2354 / 3126 | 1326 / 3426 | p1, 1945001147 | p2, 1945001148 |
| 4 | released-bc | MB482 ↔ MB108 | 3614 / 6135 | 4135 / 2614 | p1, 1945001184 | p2, 1945001185 |
| 4 | released-bc | MB244 ↔ MB393 | 4625 / 2643 | 4513 / 4625 | p2, 1945001221 | p1, 1945001222 |
| 4 | independent-ppo | MB287 ↔ MB215 | 2634 / 6324 | 6412 / 2413 | p1, 1945001258 | p2, 1945001259 |
| 4 | independent-ppo | MB393 ↔ MB427 | 2435 / 5436 | 4625 / 2645 | p2, 1945001295 | p1, 1945001296 |
| 4 | round2-reference | MB73 ↔ MB427 | 2316 / 4615 | 6415 / 3412 | p1, 1945001332 | p2, 1945001333 |
| 4 | round2-reference | MB440 ↔ MB508 | 6324 / 6425 | 4316 / 3645 | p2, 1945001369 | p1, 1945001370 |
| 4 | champion-heuristic | MB19 ↔ MB438 | 2354 / 6125 | 2146 / 2356 | p1, 1945001406 | p2, 1945001407 |
| 4 | champion-heuristic | MB198 ↔ MB173 | 4326 / 2316 | 2346 / 6345 | p2, 1945001443 | p1, 1945001444 |
| 4 | champion-heuristic | MB463 ↔ MB440 | 2154 / 3146 | 3126 / 2153 | p1, 1945001480 | p2, 1945001481 |
| 4 | champion-heuristic | MB560 ↔ MB190 | 2345 / 2345 | 2456 / 3214 | p2, 1945001517 | p1, 1945001518 |
| 4 | champion-heuristic | MB428 ↔ MB198 | 5316 / 4356 | 6345 / 3516 | p1, 1945001554 | p2, 1945001555 |
| 4 | champion-bc-reply | MB73 ↔ MB421 | 4326 / 2634 | 6345 / 2614 | p2, 1945001591 | p1, 1945001592 |
| 4 | champion-bc-reply | MB226 ↔ MB27 | 2354 / 4326 | 4326 / 3254 | p1, 1945001628 | p2, 1945001629 |
| 4 | champion-bc-reply | MB352 ↔ MB29 | 2345 / 2346 | 2534 / 5213 | p2, 1945001665 | p1, 1945001666 |
| 4 | champion-bc-reply | MB198 ↔ MB482 | 3124 / 2614 | 2614 / 6345 | p1, 1945001702 | p2, 1945001703 |
| 4 | champion-bc-reply | MB463 ↔ MB462 | 2146 / 2135 | 2635 / 2146 | p2, 1945001739 | p1, 1945001740 |
| 5 | released-bc | MB482 ↔ MB351 | 2416 / 2346 | 2356 / 2416 | p2, 1945001776 | p1, 1945001777 |
| 5 | released-bc | MB10 ↔ MB482 | 2145 / 3124 | 3614 / 2145 | p1, 1945001813 | p2, 1945001814 |
| 5 | independent-ppo | MB486 ↔ MB190 | 4316 / 5146 | 2136 / 3416 | p2, 1945001850 | p1, 1945001851 |
| 5 | independent-ppo | MB539 ↔ MB438 | 4325 / 6123 | 6325 / 4326 | p1, 1945001887 | p2, 1945001888 |
| 5 | round2-reference | MB361 ↔ MB508 | 4625 / 4652 | 3416 / 4625 | p2, 1945001924 | p1, 1945001925 |
| 5 | round2-reference | MB128 ↔ MB390 | 2345 / 2315 | 2136 / 2345 | p1, 1945001961 | p2, 1945001962 |
| 5 | champion-heuristic | MB421 ↔ MB306 | 4613 / 4125 | 1235 / 4236 | p2, 1945001998 | p1, 1945001999 |
| 5 | champion-heuristic | MB440 ↔ MB323 | 5134 / 6345 | 6354 / 3154 | p1, 1945002035 | p2, 1945002036 |
| 5 | champion-heuristic | MB562 ↔ MB241 | 3425 / 4325 | 2356 / 3425 | p2, 1945002072 | p1, 1945002073 |
| 5 | champion-heuristic | MB36 ↔ MB508 | 3124 / 2416 | 4316 / 3412 | p1, 1945002109 | p2, 1945002110 |
| 5 | champion-heuristic | MB471 ↔ MB29 | 1452 / 6234 | 3214 / 2413 | p2, 1945002146 | p1, 1945002147 |
| 5 | champion-bc-reply | MB241 ↔ MB172 | 4325 / 3146 | 4213 / 4235 | p1, 1945002183 | p2, 1945002184 |
| 5 | champion-bc-reply | MB393 ↔ MB4 | 2514 / 4215 | 4315 / 2346 | p2, 1945002220 | p1, 1945002221 |
| 5 | champion-bc-reply | MB187 ↔ MB560 | 2345 / 2534 | 4213 / 3245 | p1, 1945002257 | p2, 1945002258 |
| 5 | champion-bc-reply | MB287 ↔ MB27 | 3214 / 4326 | 3246 / 1345 | p2, 1945002294 | p1, 1945002295 |
| 5 | champion-bc-reply | MB187 ↔ MB109 | 3416 / 2315 | 2435 / 3426 | p1, 1945002331 | p2, 1945002332 |

## Roster slot key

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
| MB198 | Whimsicott | Swampert | Pelipper | Archaludon | Basculegion | Floette-Eternal |
| MB215 | Delphox | Glimmora | Tsareena (F) | Whimsicott | Tinkaton (F) | Milotic |
| MB226 | Metagross | Eelektross | Grimmsnarl (M) | Maushold-Four | Annihilape | Gardevoir |
| MB241 | Staraptor | Grimmsnarl (M) | Venusaur | Sylveon | Pyroar | Ninetales |
| MB244 | Froslass (F) | Kingambit | Sinistcha | Blaziken | Basculegion (M) | Sneasler |
| MB27 | Swampert | Basculegion (M) | Floette-Eternal (F) | Pelipper | Sinistcha | Archaludon |
| MB287 | Whimsicott | Charizard | Incineroar | Basculegion (M) | Mawile | Farigiraf |
| MB29 | Dragonite | Gyarados | Azumarill | Garchomp | Milotic | Politoed |
| MB306 | Gengar | Scrafty | Snorlax | Incineroar | Ninetales-Alola | Dragonite |
| MB313 | Staraptor | Houndstone | Tyranitar | Rotom-Wash | Excadrill | Venusaur |
| MB314 | Farigiraf | Incineroar | Sylveon | Blastoise | Kingambit | Drampa |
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
| MB445 | Toxapex | Annihilape | Incineroar | Garchomp | Venusaur | Charizard |
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB463 | Malamar | Whimsicott | Audino | Dragapult | Chandelure | Overqwil |
| MB471 | Maushold-Four | Blastoise | Sinistcha | Whimsicott | Kingambit | Basculegion |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB486 | Garchomp | Venusaur | Incineroar | Charizard | Toxapex | Annihilape |
| MB508 | Metagross | Incineroar (M) | Sinistcha | Tyranitar (F) | Excadrill (F) | Dragonite (M) |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB560 | Archaludon | Sneasler | Starmie | Kingambit | Pelipper | Sinistcha |
| MB562 | Tyranitar (M) | Excadrill (F) | Staraptor (F) | Milotic (F) | Gholdengo | Sinistcha-Masterpiece |
| MB73 | Swampert | Pelipper | Basculegion (M) | Archaludon | Sylveon | Sinistcha |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

[Locked fixtures](inputs.json) · [Paired scores and replay hashes](selection.json) · [Study report](README.md)
