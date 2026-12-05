# Which teams and lineups did the joint policies actually play?

The 128 full games cover 64 distinct roster pairs and 57 tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.

A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.

| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |
|---:|---|---|---|---|---|---|
| 2 | released-bc | MB501 ↔ MB562 | 4125 / 3514 | 4325 / 4126 | p1, 1456600000 | p2, 1456600001 |
| 2 | released-bc | MB562 ↔ MB314 | 4325 / 1325 | 3215 / 4625 | p2, 1456600043 | p1, 1456600044 |
| 2 | independent-ppo | MB287 ↔ MB4 | 4213 / 4325 | 4325 / 2613 | p1, 1456600086 | p2, 1456600087 |
| 2 | independent-ppo | MB108 ↔ MB51 | 1423 / 2314 | 2136 / 4513 | p2, 1456600129 | p1, 1456600130 |
| 2 | round2-reference | MB314 ↔ MB501 | 5312 / 6345 | 6413 / 5412 | p1, 1456600172 | p2, 1456600173 |
| 2 | round2-reference | MB314 ↔ MB10 | 6213 / 2134 | 3215 / 4325 | p2, 1456600215 | p1, 1456600216 |
| 2 | champion-heuristic | MB319 ↔ MB36 | 6324 / 2314 | 5134 / 6314 | p1, 1456600258 | p2, 1456600259 |
| 2 | champion-heuristic | MB562 ↔ MB129 | 3426 / 6453 | 4265 / 3426 | p2, 1456600301 | p1, 1456600302 |
| 2 | champion-heuristic | MB427 ↔ MB560 | 6214 / 4325 | 2435 / 6415 | p1, 1456600344 | p2, 1456600345 |
| 2 | champion-heuristic | MB339 ↔ MB29 | 4135 / 2136 | 2136 / 4316 | p2, 1456600387 | p1, 1456600388 |
| 2 | champion-heuristic | MB36 ↔ MB128 | 2134 / 2346 | 2345 / 6314 | p1, 1456600430 | p2, 1456600431 |
| 2 | champion-bc-reply | MB10 ↔ MB19 | 2134 / 4326 | 3426 / 2146 | p2, 1456600473 | p1, 1456600474 |
| 2 | champion-bc-reply | MB306 ↔ MB381 | 2416 / 2635 | 2156 / 4126 | p1, 1456600516 | p2, 1456600517 |
| 2 | champion-bc-reply | MB198 ↔ MB539 | 3425 / 4316 | 4156 / 3426 | p2, 1456600559 | p1, 1456600560 |
| 2 | champion-bc-reply | MB562 ↔ MB482 | 3425 / 2615 | 3216 / 3425 | p1, 1456600602 | p2, 1456600603 |
| 2 | champion-bc-reply | MB319 ↔ MB471 | 6341 / 2356 | 2416 / 6345 | p2, 1456600645 | p1, 1456600646 |
| 3 | released-bc | MB73 ↔ MB471 | 2314 / 4126 | 4126 / 2314 | p2, 1456600688 | p1, 1456600689 |
| 3 | released-bc | MB462 ↔ MB393 | 4326 / 2356 | 2356 / 4516 | p1, 1456600731 | p2, 1456600732 |
| 3 | independent-ppo | MB560 ↔ MB351 | 5326 / 5324 | 5213 / 5324 | p2, 1456600774 | p1, 1456600775 |
| 3 | independent-ppo | MB428 ↔ MB255 | 3516 / 1234 | 1245 / 3215 | p1, 1456600817 | p2, 1456600818 |
| 3 | round2-reference | MB351 ↔ MB421 | 4213 / 2635 | 6235 / 1254 | p2, 1456600860 | p1, 1456600861 |
| 3 | round2-reference | MB482 ↔ MB4 | 6415 / 1325 | 1325 / 4615 | p1, 1456600903 | p2, 1456600904 |
| 3 | champion-heuristic | MB339 ↔ MB27 | 4623 / 3426 | 4326 / 4236 | p2, 1456600946 | p1, 1456600947 |
| 3 | champion-heuristic | MB187 ↔ MB457 | 3125 / 2513 | 2514 / 2354 | p1, 1456600989 | p2, 1456600990 |
| 3 | champion-heuristic | MB109 ↔ MB255 | 6123 / 2154 | 1254 / 1635 | p2, 1456601032 | p1, 1456601033 |
| 3 | champion-heuristic | MB147 ↔ MB187 | 4312 / 4356 | 4356 / 4312 | p1, 1456601075 | p2, 1456601076 |
| 3 | champion-heuristic | MB198 ↔ MB216 | 3426 / 2634 | 5246 / 3146 | p2, 1456601118 | p1, 1456601119 |
| 3 | champion-bc-reply | MB172 ↔ MB36 | 6314 / 1324 | 1324 / 4326 | p1, 1456601161 | p2, 1456601162 |
| 3 | champion-bc-reply | MB4 ↔ MB362 | 2315 / 4321 | 4315 / 1345 | p2, 1456601204 | p1, 1456601205 |
| 3 | champion-bc-reply | MB362 ↔ MB438 | 4326 / 2134 | 2346 / 4312 | p1, 1456601247 | p2, 1456601248 |
| 3 | champion-bc-reply | MB444 ↔ MB19 | 2135 / 4236 | 2356 / 2316 | p2, 1456601290 | p1, 1456601291 |
| 3 | champion-bc-reply | MB40 ↔ MB556 | 2314 / 1345 | 1426 / 6315 | p1, 1456601333 | p2, 1456601334 |
| 4 | released-bc | MB444 ↔ MB109 | 6315 / 6312 | 4312 / 6325 | p1, 1456601376 | p2, 1456601377 |
| 4 | released-bc | MB318 ↔ MB314 | 1523 / 1435 | 1325 / 5126 | p2, 1456601419 | p1, 1456601420 |
| 4 | independent-ppo | MB381 ↔ MB323 | 1246 / 2356 | 3256 / 1423 | p1, 1456601462 | p2, 1456601463 |
| 4 | independent-ppo | MB10 ↔ MB393 | 2135 / 2415 | 2436 / 2316 | p2, 1456601505 | p1, 1456601506 |
| 4 | round2-reference | MB462 ↔ MB560 | 1365 / 4325 | 4326 / 1356 | p1, 1456601548 | p2, 1456601549 |
| 4 | round2-reference | MB501 ↔ MB165 | 4612 / 1635 | 6134 / 4123 | p2, 1456601591 | p1, 1456601592 |
| 4 | champion-heuristic | MB244 ↔ MB501 | 2356 / 1456 | 1456 / 2456 | p1, 1456601634 | p2, 1456601635 |
| 4 | champion-heuristic | MB362 ↔ MB51 | 4312 / 2314 | 2136 / 4326 | p2, 1456601677 | p1, 1456601678 |
| 4 | champion-heuristic | MB501 ↔ MB508 | 4625 / 4123 | 4312 / 4615 | p1, 1456601720 | p2, 1456601721 |
| 4 | champion-heuristic | MB190 ↔ MB291 | 2345 / 5214 | 2314 / 2345 | p2, 1456601763 | p1, 1456601764 |
| 4 | champion-heuristic | MB173 ↔ MB287 | 4625 / 2314 | 6214 / 6425 | p1, 1456601806 | p2, 1456601807 |
| 4 | champion-bc-reply | MB198 ↔ MB457 | 3246 / 5423 | 3124 / 2345 | p2, 1456601849 | p1, 1456601850 |
| 4 | champion-bc-reply | MB4 ↔ MB390 | 6213 / 4352 | 4325 / 2315 | p1, 1456601892 | p2, 1456601893 |
| 4 | champion-bc-reply | MB427 ↔ MB241 | 6314 / 5326 | 2346 / 6312 | p2, 1456601935 | p1, 1456601936 |
| 4 | champion-bc-reply | MB27 ↔ MB508 | 6345 / 1324 | 4316 / 6324 | p1, 1456601978 | p2, 1456601979 |
| 4 | champion-bc-reply | MB73 ↔ MB486 | 4326 / 4256 | 4326 / 3214 | p2, 1456602021 | p1, 1456602022 |
| 5 | released-bc | MB147 ↔ MB486 | 6314 / 4615 | 4615 / 3412 | p2, 1456602064 | p1, 1456602065 |
| 5 | released-bc | MB556 ↔ MB381 | 6425 / 2154 | 2156 / 1426 | p1, 1456602107 | p2, 1456602108 |
| 5 | independent-ppo | MB245 ↔ MB29 | 5326 / 3254 | 2345 / 2316 | p2, 1456602150 | p1, 1456602151 |
| 5 | independent-ppo | MB438 ↔ MB190 | 2345 / 6245 | 5346 / 2645 | p1, 1456602193 | p2, 1456602194 |
| 5 | round2-reference | MB129 ↔ MB486 | 6345 / 4356 | 2546 / 2645 | p2, 1456602236 | p1, 1456602237 |
| 5 | round2-reference | MB255 ↔ MB463 | 2346 / 1356 | 1356 / 1325 | p1, 1456602279 | p2, 1456602280 |
| 5 | champion-heuristic | MB198 ↔ MB19 | 6345 / 4312 | 6432 / 3526 | p2, 1456602322 | p1, 1456602323 |
| 5 | champion-heuristic | MB362 ↔ MB128 | 4235 / 2536 | 1645 / 4326 | p1, 1456602365 | p2, 1456602366 |
| 5 | champion-heuristic | MB40 ↔ MB79 | 2136 / 4325 | 4356 / 1324 | p2, 1456602408 | p1, 1456602409 |
| 5 | champion-heuristic | MB339 ↔ MB172 | 4623 / 3146 | 4215 / 4623 | p1, 1456602451 | p2, 1456602452 |
| 5 | champion-heuristic | MB361 ↔ MB40 | 4236 / 3124 | 4315 / 4235 | p2, 1456602494 | p1, 1456602495 |
| 5 | champion-bc-reply | MB27 ↔ MB19 | 3426 / 4236 | 3214 / 3426 | p1, 1456602537 | p2, 1456602538 |
| 5 | champion-bc-reply | MB40 ↔ MB291 | 1325 / 2314 | 2314 / 1235 | p2, 1456602580 | p1, 1456602581 |
| 5 | champion-bc-reply | MB198 ↔ MB562 | 3426 / 2435 | 4325 / 3426 | p1, 1456602623 | p2, 1456602624 |
| 5 | champion-bc-reply | MB147 ↔ MB508 | 4312 / 4316 | 6435 / 4312 | p2, 1456602666 | p1, 1456602667 |
| 5 | champion-bc-reply | MB314 ↔ MB560 | 1356 / 2346 | 1324 / 1345 | p1, 1456602709 | p2, 1456602710 |

## Roster slot key

| Team | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| MB10 | Floette-Eternal (F) | Sneasler | Incineroar | Sinistcha | Rotom-Wash | Metagross |
| MB108 | Raichu | Whimsicott | Garchomp | Incineroar | Kingambit | Sylveon |
| MB109 | Swampert-Mega | Pelipper | Basculegion (M) | Archaludon | Sinistcha-Masterpiece | Grimmsnarl (M) |
| MB128 | Vileplume | Kangaskhan | Farigiraf | Torkoal | Basculegion | Kommo-o |
| MB129 | Pyroar-Mega | Whimsicott | Ninetales | Farigiraf | Basculegion (M) | Floette-Mega (F) |
| MB147 | Metagross | Sneasler | Hydreigon | Incineroar | Aerodactyl | Floette-Eternal (F) |
| MB165 | Farigiraf | Staraptor | Torkoal | Vileplume | Mawile | Kingambit |
| MB172 | Raichu | Sableye | Pelipper | Archaludon | Sinistcha | Sneasler |
| MB173 | Whimsicott | Staraptor | Garchomp | Incineroar | Sinistcha | Glimmora |
| MB187 | Whimsicott | Incineroar | Floette-Eternal (F) | Farigiraf | Garchomp | Basculegion (M) |
| MB19 | Eelektross | Grimmsnarl (M) | Gholdengo | Sneasler | Aerodactyl | Kingambit |
| MB190 | Blaziken | Dragonite | Kingambit | Gholdengo | Ninetales-Alola | Basculegion (M) |
| MB198 | Whimsicott | Swampert | Pelipper | Archaludon | Basculegion | Floette-Eternal |
| MB216 | Pelipper | Swampert | Archaludon | Politoed | Floette-Eternal (F) | Sinistcha |
| MB241 | Staraptor | Grimmsnarl (M) | Venusaur | Sylveon | Pyroar | Ninetales |
| MB244 | Froslass (F) | Kingambit | Sinistcha | Blaziken | Basculegion (M) | Sneasler |
| MB245 | Pelipper | Swampert | Archaludon | Incineroar | Whimsicott | Staraptor |
| MB255 | Bellibolt | Sableye | Garchomp | Basculegion (M) | Charizard | Sylveon |
| MB27 | Swampert | Basculegion (M) | Floette-Eternal (F) | Pelipper | Sinistcha | Archaludon |
| MB287 | Whimsicott | Charizard | Incineroar | Basculegion (M) | Mawile | Farigiraf |
| MB29 | Dragonite | Gyarados | Azumarill | Garchomp | Milotic | Politoed |
| MB291 | Whimsicott | Staraptor | Farigiraf | Kingambit | Typhlosion-Hisui | Floette-Eternal (F) |
| MB306 | Gengar | Scrafty | Snorlax | Incineroar | Ninetales-Alola | Dragonite |
| MB314 | Farigiraf | Incineroar | Sylveon | Blastoise | Kingambit | Drampa |
| MB318 | Raichu | Gholdengo | Whimsicott | Sinistcha | Kommo-o | Incineroar |
| MB319 | Dragapult | Sylveon | Lopunny | Ninetales-Alola | Volcarona | Glimmora |
| MB323 | Meganium | Pelipper | Swampert | Sableye | Archaludon | Sneasler |
| MB339 | Lycanroc-Dusk | Hydreigon | Talonflame | Venusaur | Metagross | Primarina |
| MB351 | Metagross | Hydreigon | Milotic | Lycanroc-Dusk | Talonflame | Venusaur |
| MB36 | Dragalge | Grimmsnarl (M) | Incineroar | Sinistcha | Eelektross | Hydreigon |
| MB361 | Charizard-Mega-Y | Glimmora-Mega | Kingambit | Mamoswine | Basculegion (M) | Whimsicott |
| MB362 | Blastoise | Delphox | Incineroar | Sneasler | Sinistcha | Maushold-Four |
| MB381 | Scolipede | Raichu | Sinistcha | Weavile | Ceruledge | Milotic |
| MB390 | Milotic | Sinistcha | Delphox | Sneasler | Kingambit | Raichu-Mega-Y |
| MB393 | Floette-Eternal (F) | Sneasler | Kingambit | Basculegion (M) | Garchomp | Delphox |
| MB4 | Staraptor | Whimsicott | Glimmora | Kingambit | Basculegion (M) | Garchomp |
| MB40 | Raichu | Sylveon | Garchomp | Whimsicott | Gyarados | Gholdengo |
| MB421 | Mamoswine | Talonflame | Gholdengo | Sylveon | Sneasler | Raichu |
| MB427 | Pyroar | Aerodactyl | Torkoal | Venusaur | Farigiraf | Sylveon |
| MB428 | Farigiraf (F) | Torkoal (M) | Mawile (F) | Sneasler (M) | Blastoise (M) | Vivillon-Fancy (M) |
| MB438 | Aerodactyl (M) | Mawile (M) | Basculegion-F (F) | Kommo-o (F) | Torkoal (M) | Farigiraf (M) |
| MB444 | Charizard | Incineroar | Venusaur | Pelipper | Archaludon | Hydreigon |
| MB457 | Gengar | Incineroar | Archaludon | Politoed | Aerodactyl | Kingambit |
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB463 | Malamar | Whimsicott | Audino | Dragapult | Chandelure | Overqwil |
| MB471 | Maushold-Four | Blastoise | Sinistcha | Whimsicott | Kingambit | Basculegion |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB486 | Garchomp | Venusaur | Incineroar | Charizard | Toxapex | Annihilape |
| MB501 | Slowking-Galar (F) | Dragonite (M) | Sinistcha | Farigiraf (M) | Mawile (M) | Incineroar (M) |
| MB508 | Metagross | Incineroar (M) | Sinistcha | Tyranitar (F) | Excadrill (F) | Dragonite (M) |
| MB51 | Aerodactyl | Blaziken | Garchomp | Metagross | Rotom-Wash | Sinistcha |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB560 | Archaludon | Sneasler | Starmie | Kingambit | Pelipper | Sinistcha |
| MB562 | Tyranitar (M) | Excadrill (F) | Staraptor (F) | Milotic (F) | Gholdengo | Sinistcha-Masterpiece |
| MB73 | Swampert | Pelipper | Basculegion (M) | Archaludon | Sylveon | Sinistcha |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

## Training and frozen league

The public forecast fitting pool used 274 tournament rosters. The policy training schedule below records every seed, opponent, roster direction, seat and simulator seed for all four rounds. Each arm played 256 training games per seed. The round reports record the resulting fours.

[Exact fitting matchups and all PPO schedules](inputs.json) · [Training fours by checkpoint and round](updates/) · [Evaluation scores and replay hashes](selection.json) · [640-game league matrix and 1,280-game confirmation schedule](../sketch5-mb-contextual-reply-learning/team-matrices.json)
