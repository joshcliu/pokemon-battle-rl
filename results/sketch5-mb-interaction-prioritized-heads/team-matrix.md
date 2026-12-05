# Which teams and lineups did the joint policies actually play?

The 128 full games cover 64 distinct roster pairs and 53 tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.

A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.

| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |
|---:|---|---|---|---|---|---|
| 2 | released-bc | MB351 ↔ MB438 | 2316 / 2134 | 6123 / 2316 | p1, 1972000000 | p2, 1972000001 |
| 2 | released-bc | MB438 ↔ MB339 | 3125 / 2436 | 2465 / 6125 | p2, 1972000037 | p1, 1972000038 |
| 2 | independent-ppo | MB165 ↔ MB19 | 2156 / 2314 | 2134 / 2156 | p1, 1972000074 | p2, 1972000075 |
| 2 | independent-ppo | MB314 ↔ MB165 | 1325 / 2153 | 6123 / 1325 | p2, 1972000111 | p1, 1972000112 |
| 2 | round2-reference | MB343 ↔ MB314 | 6345 / 3152 | 5312 / 6314 | p1, 1972000148 | p2, 1972000149 |
| 2 | round2-reference | MB79 ↔ MB36 | 1345 / 2314 | 6234 / 4156 | p2, 1972000185 | p1, 1972000186 |
| 2 | champion-heuristic | MB390 ↔ MB226 | 3256 / 3415 | 4312 / 6324 | p1, 1972000222 | p2, 1972000223 |
| 2 | champion-heuristic | MB556 ↔ MB486 | 1426 / 4356 | 2346 / 1246 | p2, 1972000259 | p1, 1972000260 |
| 2 | champion-heuristic | MB190 ↔ MB428 | 2145 / 3625 | 6325 / 2146 | p1, 1972000296 | p2, 1972000297 |
| 2 | champion-heuristic | MB215 ↔ MB444 | 6214 / 4315 | 4315 / 2413 | p2, 1972000333 | p1, 1972000334 |
| 2 | champion-heuristic | MB245 ↔ MB462 | 2314 / 1346 | 1346 / 4635 | p1, 1972000370 | p2, 1972000371 |
| 2 | champion-bc-reply | MB539 ↔ MB427 | 4625 / 5613 | 2436 / 6415 | p2, 1972000407 | p1, 1972000408 |
| 2 | champion-bc-reply | MB245 ↔ MB421 | 4612 / 4236 | 4213 / 6214 | p1, 1972000444 | p2, 1972000445 |
| 2 | champion-bc-reply | MB463 ↔ MB393 | 6124 / 2314 | 2314 / 1243 | p2, 1972000481 | p1, 1972000482 |
| 2 | champion-bc-reply | MB393 ↔ MB287 | 2356 / 2643 | 2635 / 2354 | p1, 1972000518 | p2, 1972000519 |
| 2 | champion-bc-reply | MB421 ↔ MB172 | 6423 / 6213 | 4136 / 6435 | p2, 1972000555 | p1, 1972000556 |
| 3 | released-bc | MB445 ↔ MB462 | 2146 / 6325 | 5614 / 2546 | p2, 1972000592 | p1, 1972000593 |
| 3 | released-bc | MB421 ↔ MB287 | 2346 / 2413 | 2314 / 4256 | p1, 1972000629 | p2, 1972000630 |
| 3 | independent-ppo | MB27 ↔ MB421 | 4326 / 3614 | 2634 / 4326 | p2, 1972000666 | p1, 1972000667 |
| 3 | independent-ppo | MB428 ↔ MB216 | 3214 / 4356 | 2634 / 6423 | p1, 1972000703 | p2, 1972000704 |
| 3 | round2-reference | MB79 ↔ MB457 | 3425 / 5432 | 5436 / 3524 | p2, 1972000740 | p1, 1972000741 |
| 3 | round2-reference | MB482 ↔ MB323 | 2415 / 6423 | 6235 / 2614 | p1, 1972000777 | p2, 1972000778 |
| 3 | champion-heuristic | MB352 ↔ MB427 | 2456 / 2415 | 2415 / 2415 | p2, 1972000814 | p1, 1972000815 |
| 3 | champion-heuristic | MB29 ↔ MB10 | 2146 / 1234 | 5124 / 2653 | p1, 1972000851 | p2, 1972000852 |
| 3 | champion-heuristic | MB36 ↔ MB241 | 1324 / 2314 | 2315 / 3126 | p2, 1972000888 | p1, 1972000889 |
| 3 | champion-heuristic | MB172 ↔ MB457 | 1364 / 1634 | 6312 / 6341 | p1, 1972000925 | p2, 1972000926 |
| 3 | champion-heuristic | MB172 ↔ MB390 | 4136 / 4316 | 4123 / 6124 | p2, 1972000962 | p1, 1972000963 |
| 3 | champion-bc-reply | MB165 ↔ MB508 | 1245 / 6314 | 4623 / 1253 | p1, 1972000999 | p2, 1972001000 |
| 3 | champion-bc-reply | MB427 ↔ MB51 | 5416 / 2456 | 2435 / 2314 | p2, 1972001036 | p1, 1972001037 |
| 3 | champion-bc-reply | MB471 ↔ MB486 | 2416 / 4326 | 3124 / 2146 | p1, 1972001073 | p2, 1972001074 |
| 3 | champion-bc-reply | MB287 ↔ MB109 | 3645 / 6124 | 6124 / 2356 | p2, 1972001110 | p1, 1972001111 |
| 3 | champion-bc-reply | MB79 ↔ MB381 | 2346 / 2456 | 2456 / 4356 | p1, 1972001147 | p2, 1972001148 |
| 4 | released-bc | MB393 ↔ MB323 | 2316 / 3256 | 3416 / 2634 | p1, 1972001184 | p2, 1972001185 |
| 4 | released-bc | MB187 ↔ MB129 | 5314 / 4135 | 4635 / 6523 | p2, 1972001221 | p1, 1972001222 |
| 4 | independent-ppo | MB343 ↔ MB108 | 1356 / 1346 | 2135 / 6345 | p1, 1972001258 | p2, 1972001259 |
| 4 | independent-ppo | MB10 ↔ MB562 | 1345 / 3245 | 3425 / 2134 | p2, 1972001295 | p1, 1972001296 |
| 4 | round2-reference | MB244 ↔ MB339 | 4625 / 2436 | 5623 / 4625 | p1, 1972001332 | p2, 1972001333 |
| 4 | round2-reference | MB108 ↔ MB562 | 5136 / 4326 | 4325 / 4315 | p2, 1972001369 | p1, 1972001370 |
| 4 | champion-heuristic | MB486 ↔ MB438 | 6514 / 3145 | 2143 / 6514 | p1, 1972001406 | p2, 1972001407 |
| 4 | champion-heuristic | MB438 ↔ MB27 | 6325 / 2416 | 4326 / 3625 | p2, 1972001443 | p1, 1972001444 |
| 4 | champion-heuristic | MB109 ↔ MB381 | 4632 / 2456 | 4256 / 6315 | p1, 1972001480 | p2, 1972001481 |
| 4 | champion-heuristic | MB318 ↔ MB438 | 1645 / 1625 | 1234 / 6125 | p2, 1972001517 | p1, 1972001518 |
| 4 | champion-heuristic | MB428 ↔ MB29 | 6123 / 6415 | 6315 / 6123 | p1, 1972001554 | p2, 1972001555 |
| 4 | champion-bc-reply | MB244 ↔ MB215 | 2613 / 6215 | 6215 / 4325 | p2, 1972001591 | p1, 1972001592 |
| 4 | champion-bc-reply | MB215 ↔ MB109 | 6325 / 6315 | 2613 / 6423 | p1, 1972001628 | p2, 1972001629 |
| 4 | champion-bc-reply | MB323 ↔ MB165 | 4325 / 2136 | 2135 / 4635 | p2, 1972001665 | p1, 1972001666 |
| 4 | champion-bc-reply | MB361 ↔ MB445 | 4625 / 2456 | 6415 / 4326 | p1, 1972001702 | p2, 1972001703 |
| 4 | champion-bc-reply | MB351 ↔ MB462 | 3426 / 3246 | 4326 / 3426 | p2, 1972001739 | p1, 1972001740 |
| 5 | released-bc | MB339 ↔ MB128 | 2643 / 2346 | 5613 / 2436 | p2, 1972001776 | p1, 1972001777 |
| 5 | released-bc | MB438 ↔ MB306 | 2345 / 1426 | 3425 / 6125 | p1, 1972001813 | p2, 1972001814 |
| 5 | independent-ppo | MB539 ↔ MB444 | 4326 / 2315 | 4315 / 4156 | p2, 1972001850 | p1, 1972001851 |
| 5 | independent-ppo | MB390 ↔ MB173 | 6134 / 4326 | 6325 / 6324 | p1, 1972001887 | p2, 1972001888 |
| 5 | round2-reference | MB352 ↔ MB10 | 2314 / 2314 | 2314 / 2314 | p2, 1972001924 | p1, 1972001925 |
| 5 | round2-reference | MB27 ↔ MB108 | 4326 / 1536 | 1356 / 1324 | p1, 1972001961 | p2, 1972001962 |
| 5 | champion-heuristic | MB313 ↔ MB128 | 5634 / 2346 | 6235 / 4635 | p2, 1972001998 | p1, 1972001999 |
| 5 | champion-heuristic | MB427 ↔ MB351 | 6314 / 4236 | 4236 / 2416 | p1, 1972002035 | p2, 1972002036 |
| 5 | champion-heuristic | MB190 ↔ MB165 | 4526 / 2136 | 2634 / 2146 | p2, 1972002072 | p1, 1972002073 |
| 5 | champion-heuristic | MB129 ↔ MB108 | 2316 / 3415 | 4315 / 6245 | p1, 1972002109 | p2, 1972002110 |
| 5 | champion-heuristic | MB29 ↔ MB241 | 2156 / 5324 | 5324 / 2156 | p2, 1972002146 | p1, 1972002147 |
| 5 | champion-bc-reply | MB428 ↔ MB19 | 6532 / 6345 | 2346 / 5623 | p1, 1972002183 | p2, 1972002184 |
| 5 | champion-bc-reply | MB463 ↔ MB381 | 4156 / 2456 | 2456 / 6143 | p2, 1972002220 | p1, 1972002221 |
| 5 | champion-bc-reply | MB51 ↔ MB381 | 2456 / 2456 | 2156 / 2645 | p1, 1972002257 | p2, 1972002258 |
| 5 | champion-bc-reply | MB539 ↔ MB4 | 4316 / 2345 | 4256 / 4316 | p2, 1972002294 | p1, 1972002295 |
| 5 | champion-bc-reply | MB29 ↔ MB313 | 3246 / 1635 | 1635 / 2356 | p1, 1972002331 | p2, 1972002332 |

## Roster slot key

| Team | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| MB10 | Floette-Eternal (F) | Sneasler | Incineroar | Sinistcha | Rotom-Wash | Metagross |
| MB108 | Raichu | Whimsicott | Garchomp | Incineroar | Kingambit | Sylveon |
| MB109 | Swampert-Mega | Pelipper | Basculegion (M) | Archaludon | Sinistcha-Masterpiece | Grimmsnarl (M) |
| MB128 | Vileplume | Kangaskhan | Farigiraf | Torkoal | Basculegion | Kommo-o |
| MB129 | Pyroar-Mega | Whimsicott | Ninetales | Farigiraf | Basculegion (M) | Floette-Mega (F) |
| MB165 | Farigiraf | Staraptor | Torkoal | Vileplume | Mawile | Kingambit |
| MB172 | Raichu | Sableye | Pelipper | Archaludon | Sinistcha | Sneasler |
| MB173 | Whimsicott | Staraptor | Garchomp | Incineroar | Sinistcha | Glimmora |
| MB187 | Whimsicott | Incineroar | Floette-Eternal (F) | Farigiraf | Garchomp | Basculegion (M) |
| MB19 | Eelektross | Grimmsnarl (M) | Gholdengo | Sneasler | Aerodactyl | Kingambit |
| MB190 | Blaziken | Dragonite | Kingambit | Gholdengo | Ninetales-Alola | Basculegion (M) |
| MB215 | Delphox | Glimmora | Tsareena (F) | Whimsicott | Tinkaton (F) | Milotic |
| MB216 | Pelipper | Swampert | Archaludon | Politoed | Floette-Eternal (F) | Sinistcha |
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
| MB444 | Charizard | Incineroar | Venusaur | Pelipper | Archaludon | Hydreigon |
| MB445 | Toxapex | Annihilape | Incineroar | Garchomp | Venusaur | Charizard |
| MB457 | Gengar | Incineroar | Archaludon | Politoed | Aerodactyl | Kingambit |
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB463 | Malamar | Whimsicott | Audino | Dragapult | Chandelure | Overqwil |
| MB471 | Maushold-Four | Blastoise | Sinistcha | Whimsicott | Kingambit | Basculegion |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB486 | Garchomp | Venusaur | Incineroar | Charizard | Toxapex | Annihilape |
| MB508 | Metagross | Incineroar (M) | Sinistcha | Tyranitar (F) | Excadrill (F) | Dragonite (M) |
| MB51 | Aerodactyl | Blaziken | Garchomp | Metagross | Rotom-Wash | Sinistcha |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB562 | Tyranitar (M) | Excadrill (F) | Staraptor (F) | Milotic (F) | Gholdengo | Sinistcha-Masterpiece |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

[Locked fixtures](inputs.json) · [Paired scores and replay hashes](selection.json) · [Study report](README.md)
