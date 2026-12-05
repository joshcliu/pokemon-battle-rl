# Which teams and lineups did the joint policies actually play?

The 128 full games cover 64 distinct roster pairs and 55 tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.

A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.

| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |
|---:|---|---|---|---|---|---|
| 2 | released-bc | MB29 ↔ MB463 | 6213 / 1326 | 1326 / 6213 | p1, 1567500000 | p2, 1567500001 |
| 2 | released-bc | MB319 ↔ MB361 | 6312 / 2645 | 2456 / 6312 | p2, 1567500041 | p1, 1567500042 |
| 2 | independent-ppo | MB508 ↔ MB216 | 5634 / 2436 | 5426 / 5634 | p1, 1567500082 | p2, 1567500083 |
| 2 | independent-ppo | MB318 ↔ MB361 | 1325 / 4623 | 4623 / 6145 | p2, 1567500123 | p1, 1567500124 |
| 2 | round2-reference | MB129 ↔ MB245 | 6215 / 6215 | 6214 / 6435 | p1, 1567500164 | p2, 1567500165 |
| 2 | round2-reference | MB40 ↔ MB539 | 6413 / 4316 | 4623 / 4315 | p2, 1567500205 | p1, 1567500206 |
| 2 | champion-heuristic | MB438 ↔ MB226 | 6125 / 2354 | 3624 / 6125 | p1, 1567500246 | p2, 1567500247 |
| 2 | champion-heuristic | MB79 ↔ MB440 | 3256 / 6123 | 6123 / 3245 | p2, 1567500287 | p1, 1567500288 |
| 2 | champion-heuristic | MB10 ↔ MB457 | 2145 / 2136 | 2136 / 4315 | p1, 1567500328 | p2, 1567500329 |
| 2 | champion-heuristic | MB318 ↔ MB343 | 5314 / 6345 | 3214 / 6124 | p2, 1567500369 | p1, 1567500370 |
| 2 | champion-heuristic | MB556 ↔ MB187 | 3126 / 2436 | 2436 / 2145 | p1, 1567500410 | p2, 1567500411 |
| 2 | champion-bc-reply | MB40 ↔ MB462 | 1325 / 4326 | 4325 / 1325 | p2, 1567500451 | p1, 1567500452 |
| 2 | champion-bc-reply | MB109 ↔ MB482 | 6234 / 2614 | 2435 / 6312 | p1, 1567500492 | p2, 1567500493 |
| 2 | champion-bc-reply | MB313 ↔ MB428 | 4623 / 5316 | 5123 / 4623 | p2, 1567500533 | p1, 1567500534 |
| 2 | champion-bc-reply | MB343 ↔ MB165 | 3614 / 2143 | 1356 / 3214 | p1, 1567500574 | p2, 1567500575 |
| 2 | champion-bc-reply | MB314 ↔ MB306 | 2145 / 5426 | 1324 / 1234 | p2, 1567500615 | p1, 1567500616 |
| 3 | released-bc | MB463 ↔ MB216 | 2146 / 3416 | 2436 / 1326 | p2, 1567500656 | p1, 1567500657 |
| 3 | released-bc | MB508 ↔ MB362 | 6425 / 4312 | 4312 / 6452 | p1, 1567500697 | p2, 1567500698 |
| 3 | independent-ppo | MB390 ↔ MB10 | 6345 / 2145 | 4123 / 1325 | p2, 1567500738 | p1, 1567500739 |
| 3 | independent-ppo | MB165 ↔ MB427 | 2156 / 5316 | 5316 / 2156 | p1, 1567500779 | p2, 1567500780 |
| 3 | round2-reference | MB27 ↔ MB187 | 4325 / 3426 | 3246 / 4326 | p2, 1567500820 | p1, 1567500821 |
| 3 | round2-reference | MB198 ↔ MB428 | 3645 / 3516 | 5316 / 3645 | p1, 1567500861 | p2, 1567500862 |
| 3 | champion-heuristic | MB343 ↔ MB390 | 4325 / 3124 | 1423 / 3215 | p2, 1567500902 | p1, 1567500903 |
| 3 | champion-heuristic | MB463 ↔ MB362 | 1326 / 4236 | 4326 / 6143 | p1, 1567500943 | p2, 1567500944 |
| 3 | champion-heuristic | MB190 ↔ MB36 | 5326 / 3164 | 2316 / 5342 | p2, 1567500984 | p1, 1567500985 |
| 3 | champion-heuristic | MB241 ↔ MB255 | 3241 / 5246 | 1246 / 3215 | p1, 1567501025 | p2, 1567501026 |
| 3 | champion-heuristic | MB560 ↔ MB10 | 4356 / 2145 | 6214 / 4352 | p2, 1567501066 | p1, 1567501067 |
| 3 | champion-bc-reply | MB482 ↔ MB421 | 6145 / 2614 | 6324 / 2614 | p1, 1567501107 | p2, 1567501108 |
| 3 | champion-bc-reply | MB421 ↔ MB501 | 4615 / 4612 | 1426 / 4635 | p2, 1567501148 | p1, 1567501149 |
| 3 | champion-bc-reply | MB255 ↔ MB172 | 5346 / 1623 | 4312 / 3614 | p1, 1567501189 | p2, 1567501190 |
| 3 | champion-bc-reply | MB508 ↔ MB339 | 6453 / 4326 | 4632 / 6435 | p2, 1567501230 | p1, 1567501231 |
| 3 | champion-bc-reply | MB351 ↔ MB255 | 2416 / 2356 | 1325 / 3246 | p1, 1567501271 | p2, 1567501272 |
| 4 | released-bc | MB440 ↔ MB556 | 6234 / 6254 | 1346 / 6123 | p1, 1567501312 | p2, 1567501313 |
| 4 | released-bc | MB440 ↔ MB172 | 5136 / 6314 | 4312 / 3146 | p2, 1567501353 | p1, 1567501354 |
| 4 | independent-ppo | MB306 ↔ MB445 | 1456 / 5346 | 6315 / 1346 | p1, 1567501394 | p2, 1567501395 |
| 4 | independent-ppo | MB508 ↔ MB36 | 2645 / 3124 | 3124 / 2416 | p2, 1567501435 | p1, 1567501436 |
| 4 | round2-reference | MB241 ↔ MB313 | 2345 / 2136 | 6135 / 2354 | p1, 1567501476 | p2, 1567501477 |
| 4 | round2-reference | MB165 ↔ MB73 | 2135 / 2314 | 2315 / 2143 | p2, 1567501517 | p1, 1567501518 |
| 4 | champion-heuristic | MB215 ↔ MB313 | 2614 / 2356 | 4325 / 2316 | p1, 1567501558 | p2, 1567501559 |
| 4 | champion-heuristic | MB556 ↔ MB463 | 3156 / 1256 | 1356 / 2156 | p2, 1567501599 | p1, 1567501600 |
| 4 | champion-heuristic | MB486 ↔ MB339 | 3145 / 2346 | 4326 / 4352 | p1, 1567501640 | p2, 1567501641 |
| 4 | champion-heuristic | MB79 ↔ MB339 | 4356 / 2436 | 2436 / 5324 | p2, 1567501681 | p1, 1567501682 |
| 4 | champion-heuristic | MB190 ↔ MB314 | 2346 / 1345 | 1245 / 5324 | p1, 1567501722 | p2, 1567501723 |
| 4 | champion-bc-reply | MB427 ↔ MB421 | 4516 / 3625 | 4635 / 2416 | p2, 1567501763 | p1, 1567501764 |
| 4 | champion-bc-reply | MB361 ↔ MB463 | 3245 / 4156 | 6314 / 2345 | p1, 1567501804 | p2, 1567501805 |
| 4 | champion-bc-reply | MB4 ↔ MB147 | 2315 / 4316 | 3416 / 3512 | p2, 1567501845 | p1, 1567501846 |
| 4 | champion-bc-reply | MB323 ↔ MB36 | 6435 / 2134 | 2134 / 3425 | p1, 1567501886 | p2, 1567501887 |
| 4 | champion-bc-reply | MB560 ↔ MB19 | 5234 / 2436 | 2436 / 2435 | p2, 1567501927 | p1, 1567501928 |
| 5 | released-bc | MB51 ↔ MB482 | 2456 / 4215 | 2614 / 2456 | p2, 1567501968 | p1, 1567501969 |
| 5 | released-bc | MB351 ↔ MB390 | 4235 / 4123 | 4123 / 4236 | p1, 1567502009 | p2, 1567502010 |
| 5 | independent-ppo | MB444 ↔ MB287 | 1345 / 2134 | 3126 / 2315 | p2, 1567502050 | p1, 1567502051 |
| 5 | independent-ppo | MB508 ↔ MB381 | 4156 / 2456 | 1645 / 1426 | p1, 1567502091 | p2, 1567502092 |
| 5 | round2-reference | MB457 ↔ MB508 | 2146 / 5423 | 5436 / 2314 | p2, 1567502132 | p1, 1567502133 |
| 5 | round2-reference | MB216 ↔ MB361 | 4312 / 2456 | 4326 / 4652 | p1, 1567502173 | p2, 1567502174 |
| 5 | champion-heuristic | MB343 ↔ MB362 | 2315 / 4315 | 4315 / 2315 | p2, 1567502214 | p1, 1567502215 |
| 5 | champion-heuristic | MB539 ↔ MB319 | 4312 / 3416 | 2435 / 6423 | p1, 1567502255 | p2, 1567502256 |
| 5 | champion-heuristic | MB462 ↔ MB215 | 4326 / 6412 | 6214 / 4326 | p2, 1567502296 | p1, 1567502297 |
| 5 | champion-heuristic | MB4 ↔ MB187 | 2145 / 3524 | 2346 / 2435 | p1, 1567502337 | p2, 1567502338 |
| 5 | champion-heuristic | MB463 ↔ MB73 | 1356 / 2314 | 2314 / 1356 | p2, 1567502378 | p1, 1567502379 |
| 5 | champion-bc-reply | MB172 ↔ MB241 | 6312 / 4325 | 4325 / 6134 | p1, 1567502419 | p2, 1567502420 |
| 5 | champion-bc-reply | MB339 ↔ MB216 | 4326 / 3456 | 5324 / 4325 | p2, 1567502460 | p1, 1567502461 |
| 5 | champion-bc-reply | MB36 ↔ MB147 | 1324 / 6423 | 6423 / 1324 | p1, 1567502501 | p2, 1567502502 |
| 5 | champion-bc-reply | MB343 ↔ MB216 | 2316 / 4236 | 2346 / 2614 | p2, 1567502542 | p1, 1567502543 |
| 5 | champion-bc-reply | MB215 ↔ MB165 | 2613 / 2345 | 2346 / 2615 | p1, 1567502583 | p2, 1567502584 |

## Roster slot key

| Team | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| MB10 | Floette-Eternal (F) | Sneasler | Incineroar | Sinistcha | Rotom-Wash | Metagross |
| MB109 | Swampert-Mega | Pelipper | Basculegion (M) | Archaludon | Sinistcha-Masterpiece | Grimmsnarl (M) |
| MB129 | Pyroar-Mega | Whimsicott | Ninetales | Farigiraf | Basculegion (M) | Floette-Mega (F) |
| MB147 | Metagross | Sneasler | Hydreigon | Incineroar | Aerodactyl | Floette-Eternal (F) |
| MB165 | Farigiraf | Staraptor | Torkoal | Vileplume | Mawile | Kingambit |
| MB172 | Raichu | Sableye | Pelipper | Archaludon | Sinistcha | Sneasler |
| MB187 | Whimsicott | Incineroar | Floette-Eternal (F) | Farigiraf | Garchomp | Basculegion (M) |
| MB19 | Eelektross | Grimmsnarl (M) | Gholdengo | Sneasler | Aerodactyl | Kingambit |
| MB190 | Blaziken | Dragonite | Kingambit | Gholdengo | Ninetales-Alola | Basculegion (M) |
| MB198 | Whimsicott | Swampert | Pelipper | Archaludon | Basculegion | Floette-Eternal |
| MB215 | Delphox | Glimmora | Tsareena (F) | Whimsicott | Tinkaton (F) | Milotic |
| MB216 | Pelipper | Swampert | Archaludon | Politoed | Floette-Eternal (F) | Sinistcha |
| MB226 | Metagross | Eelektross | Grimmsnarl (M) | Maushold-Four | Annihilape | Gardevoir |
| MB241 | Staraptor | Grimmsnarl (M) | Venusaur | Sylveon | Pyroar | Ninetales |
| MB245 | Pelipper | Swampert | Archaludon | Incineroar | Whimsicott | Staraptor |
| MB255 | Bellibolt | Sableye | Garchomp | Basculegion (M) | Charizard | Sylveon |
| MB27 | Swampert | Basculegion (M) | Floette-Eternal (F) | Pelipper | Sinistcha | Archaludon |
| MB287 | Whimsicott | Charizard | Incineroar | Basculegion (M) | Mawile | Farigiraf |
| MB29 | Dragonite | Gyarados | Azumarill | Garchomp | Milotic | Politoed |
| MB306 | Gengar | Scrafty | Snorlax | Incineroar | Ninetales-Alola | Dragonite |
| MB313 | Staraptor | Houndstone | Tyranitar | Rotom-Wash | Excadrill | Venusaur |
| MB314 | Farigiraf | Incineroar | Sylveon | Blastoise | Kingambit | Drampa |
| MB318 | Raichu | Gholdengo | Whimsicott | Sinistcha | Kommo-o | Incineroar |
| MB319 | Dragapult | Sylveon | Lopunny | Ninetales-Alola | Volcarona | Glimmora |
| MB323 | Meganium | Pelipper | Swampert | Sableye | Archaludon | Sneasler |
| MB339 | Lycanroc-Dusk | Hydreigon | Talonflame | Venusaur | Metagross | Primarina |
| MB343 | Weavile | Metagross | Blastoise | Sinistcha | Pelipper | Clefable |
| MB351 | Metagross | Hydreigon | Milotic | Lycanroc-Dusk | Talonflame | Venusaur |
| MB36 | Dragalge | Grimmsnarl (M) | Incineroar | Sinistcha | Eelektross | Hydreigon |
| MB361 | Charizard-Mega-Y | Glimmora-Mega | Kingambit | Mamoswine | Basculegion (M) | Whimsicott |
| MB362 | Blastoise | Delphox | Incineroar | Sneasler | Sinistcha | Maushold-Four |
| MB381 | Scolipede | Raichu | Sinistcha | Weavile | Ceruledge | Milotic |
| MB390 | Milotic | Sinistcha | Delphox | Sneasler | Kingambit | Raichu-Mega-Y |
| MB4 | Staraptor | Whimsicott | Glimmora | Kingambit | Basculegion (M) | Garchomp |
| MB40 | Raichu | Sylveon | Garchomp | Whimsicott | Gyarados | Gholdengo |
| MB421 | Mamoswine | Talonflame | Gholdengo | Sylveon | Sneasler | Raichu |
| MB427 | Pyroar | Aerodactyl | Torkoal | Venusaur | Farigiraf | Sylveon |
| MB428 | Farigiraf (F) | Torkoal (M) | Mawile (F) | Sneasler (M) | Blastoise (M) | Vivillon-Fancy (M) |
| MB438 | Aerodactyl (M) | Mawile (M) | Basculegion-F (F) | Kommo-o (F) | Torkoal (M) | Farigiraf (M) |
| MB440 | Malamar (M) | Maushold-Four | Mawile (F) | Sinistcha-Masterpiece | Whimsicott (M) | Incineroar (M) |
| MB444 | Charizard | Incineroar | Venusaur | Pelipper | Archaludon | Hydreigon |
| MB445 | Toxapex | Annihilape | Incineroar | Garchomp | Venusaur | Charizard |
| MB457 | Gengar | Incineroar | Archaludon | Politoed | Aerodactyl | Kingambit |
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB463 | Malamar | Whimsicott | Audino | Dragapult | Chandelure | Overqwil |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB486 | Garchomp | Venusaur | Incineroar | Charizard | Toxapex | Annihilape |
| MB501 | Slowking-Galar (F) | Dragonite (M) | Sinistcha | Farigiraf (M) | Mawile (M) | Incineroar (M) |
| MB508 | Metagross | Incineroar (M) | Sinistcha | Tyranitar (F) | Excadrill (F) | Dragonite (M) |
| MB51 | Aerodactyl | Blaziken | Garchomp | Metagross | Rotom-Wash | Sinistcha |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB560 | Archaludon | Sneasler | Starmie | Kingambit | Pelipper | Sinistcha |
| MB73 | Swampert | Pelipper | Basculegion (M) | Archaludon | Sylveon | Sinistcha |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

## Training and frozen league

The public forecast fitting pool used 274 tournament rosters. The policy training schedule below records every seed, opponent, roster direction, seat and simulator seed for all four rounds. Each arm played 256 training games per seed. The round reports record the resulting fours.

[Exact fitting matchups and all PPO schedules](inputs.json) · [Auxiliary-loss-only training fours](auxiliarylossonlyppo/updates/) · [Forecast-input-only training fours](forecastinputonlyppo/updates/) · [Original diagonal training fours](../sketch5-mb-belief-action-ppo/updates/) · [Evaluation scores and replay hashes](selection.json) · [640-game league matrix and 1,280-game confirmation schedule](../sketch5-mb-contextual-reply-learning/team-matrices.json)
