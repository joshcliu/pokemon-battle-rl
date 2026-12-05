# Which teams and lineups did the joint policies actually play?

The 128 full games cover 64 distinct roster pairs and 50 tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.

A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.

| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |
|---:|---|---|---|---|---|---|
| 2 | released-bc | MB109 ↔ MB245 | 6134 / 5326 | 5326 / 4623 | p1, 1880970000 | p2, 1880970001 |
| 2 | released-bc | MB314 ↔ MB29 | 1325 / 6325 | 6325 / 1345 | p2, 1880970037 | p1, 1880970038 |
| 2 | independent-ppo | MB226 ↔ MB10 | 2346 / 3624 | 3624 / 2346 | p1, 1880970074 | p2, 1880970075 |
| 2 | independent-ppo | MB471 ↔ MB482 | 2415 / 2614 | 2614 / 4216 | p2, 1880970111 | p1, 1880970112 |
| 2 | round2-reference | MB438 ↔ MB51 | 3125 / 2413 | 2435 / 2134 | p1, 1880970148 | p2, 1880970149 |
| 2 | round2-reference | MB51 ↔ MB287 | 2134 / 4326 | 2314 / 2134 | p2, 1880970185 | p1, 1880970186 |
| 2 | champion-heuristic | MB216 ↔ MB463 | 2345 / 1326 | 1356 / 2436 | p1, 1880970222 | p2, 1880970223 |
| 2 | champion-heuristic | MB313 ↔ MB343 | 6235 / 2315 | 2354 / 4623 | p2, 1880970259 | p1, 1880970260 |
| 2 | champion-heuristic | MB361 ↔ MB539 | 4236 / 4625 | 4625 / 4235 | p1, 1880970296 | p2, 1880970297 |
| 2 | champion-heuristic | MB427 ↔ MB128 | 5613 / 6345 | 2345 / 5613 | p2, 1880970333 | p1, 1880970334 |
| 2 | champion-heuristic | MB444 ↔ MB108 | 4356 / 1536 | 4136 / 4315 | p1, 1880970370 | p2, 1880970371 |
| 2 | champion-bc-reply | MB241 ↔ MB27 | 4325 / 6234 | 4326 / 3214 | p2, 1880970407 | p1, 1880970408 |
| 2 | champion-bc-reply | MB241 ↔ MB215 | 4312 / 6215 | 6412 / 4315 | p1, 1880970444 | p2, 1880970445 |
| 2 | champion-bc-reply | MB560 ↔ MB427 | 4253 / 6415 | 4625 / 2456 | p2, 1880970481 | p1, 1880970482 |
| 2 | champion-bc-reply | MB4 ↔ MB108 | 3214 / 1326 | 1436 / 2314 | p1, 1880970518 | p2, 1880970519 |
| 2 | champion-bc-reply | MB471 ↔ MB381 | 2136 / 2436 | 2456 / 4215 | p2, 1880970555 | p1, 1880970556 |
| 3 | released-bc | MB241 ↔ MB457 | 2314 / 2145 | 2145 / 3214 | p2, 1880970592 | p1, 1880970593 |
| 3 | released-bc | MB482 ↔ MB51 | 2614 / 2456 | 2456 / 2156 | p1, 1880970629 | p2, 1880970630 |
| 3 | independent-ppo | MB323 ↔ MB73 | 3416 / 2354 | 4256 / 4613 | p2, 1880970666 | p1, 1880970667 |
| 3 | independent-ppo | MB427 ↔ MB463 | 1346 / 6143 | 6143 / 6145 | p1, 1880970703 | p2, 1880970704 |
| 3 | round2-reference | MB463 ↔ MB10 | 6124 / 6324 | 6324 / 3216 | p2, 1880970740 | p1, 1880970741 |
| 3 | round2-reference | MB306 ↔ MB362 | 1426 / 4316 | 2346 / 1426 | p1, 1880970777 | p2, 1880970778 |
| 3 | champion-heuristic | MB445 ↔ MB444 | 2346 / 4325 | 3516 / 2416 | p2, 1880970814 | p1, 1880970815 |
| 3 | champion-heuristic | MB226 ↔ MB471 | 2346 / 2356 | 2356 / 4315 | p1, 1880970851 | p2, 1880970852 |
| 3 | champion-heuristic | MB471 ↔ MB428 | 2356 / 3216 | 6312 / 5326 | p2, 1880970888 | p1, 1880970889 |
| 3 | champion-heuristic | MB560 ↔ MB457 | 5214 / 2413 | 2134 / 2413 | p1, 1880970925 | p2, 1880970926 |
| 3 | champion-heuristic | MB187 ↔ MB362 | 2534 / 2435 | 4315 / 4536 | p2, 1880970962 | p1, 1880970963 |
| 3 | champion-bc-reply | MB287 ↔ MB129 | 6324 / 3456 | 1345 / 6325 | p1, 1880970999 | p2, 1880971000 |
| 3 | champion-bc-reply | MB108 ↔ MB486 | 1435 / 4356 | 5314 / 1325 | p2, 1880971036 | p1, 1880971037 |
| 3 | champion-bc-reply | MB457 ↔ MB19 | 2156 / 4312 | 2316 / 5412 | p1, 1880971073 | p2, 1880971074 |
| 3 | champion-bc-reply | MB79 ↔ MB445 | 2346 / 4635 | 2614 / 3246 | p2, 1880971110 | p1, 1880971111 |
| 3 | champion-bc-reply | MB381 ↔ MB390 | 4126 / 2315 | 3126 / 4126 | p1, 1880971147 | p2, 1880971148 |
| 4 | released-bc | MB462 ↔ MB390 | 1354 / 3416 | 2316 / 1246 | p1, 1880971184 | p2, 1880971185 |
| 4 | released-bc | MB172 ↔ MB352 | 4326 / 2634 | 2456 / 4325 | p2, 1880971221 | p1, 1880971222 |
| 4 | independent-ppo | MB318 ↔ MB73 | 1546 / 2143 | 2314 / 5126 | p1, 1880971258 | p2, 1880971259 |
| 4 | independent-ppo | MB314 ↔ MB79 | 2315 / 3246 | 6324 / 2435 | p2, 1880971295 | p1, 1880971296 |
| 4 | round2-reference | MB471 ↔ MB27 | 4326 / 4326 | 3426 / 4623 | p1, 1880971332 | p2, 1880971333 |
| 4 | round2-reference | MB128 ↔ MB10 | 4235 / 2314 | 3214 / 2135 | p2, 1880971369 | p1, 1880971370 |
| 4 | champion-heuristic | MB128 ↔ MB4 | 3125 / 6345 | 5146 / 3125 | p1, 1880971406 | p2, 1880971407 |
| 4 | champion-heuristic | MB73 ↔ MB486 | 3614 / 4256 | 2436 / 3214 | p2, 1880971443 | p1, 1880971444 |
| 4 | champion-heuristic | MB306 ↔ MB244 | 1456 / 2456 | 4526 / 1426 | p1, 1880971480 | p2, 1880971481 |
| 4 | champion-heuristic | MB245 ↔ MB79 | 3412 / 4325 | 4315 / 4235 | p2, 1880971517 | p1, 1880971518 |
| 4 | champion-heuristic | MB10 ↔ MB241 | 6324 / 2453 | 2453 / 2314 | p1, 1880971554 | p2, 1880971555 |
| 4 | champion-bc-reply | MB306 ↔ MB427 | 2435 / 2536 | 6213 / 1324 | p2, 1880971591 | p1, 1880971592 |
| 4 | champion-bc-reply | MB428 ↔ MB129 | 6523 / 4635 | 4356 / 3624 | p1, 1880971628 | p2, 1880971629 |
| 4 | champion-bc-reply | MB29 ↔ MB36 | 5234 / 3124 | 3142 / 5314 | p2, 1880971665 | p1, 1880971666 |
| 4 | champion-bc-reply | MB440 ↔ MB313 | 6123 / 4325 | 4253 / 6143 | p1, 1880971702 | p2, 1880971703 |
| 4 | champion-bc-reply | MB73 ↔ MB129 | 3214 / 4136 | 4356 / 2314 | p2, 1880971739 | p1, 1880971740 |
| 5 | released-bc | MB244 ↔ MB313 | 1236 / 6123 | 6123 / 4256 | p2, 1880971776 | p1, 1880971777 |
| 5 | released-bc | MB10 ↔ MB187 | 2415 / 2346 | 2346 / 2135 | p1, 1880971813 | p2, 1880971814 |
| 5 | independent-ppo | MB427 ↔ MB444 | 2456 / 2345 | 2345 / 2615 | p2, 1880971850 | p1, 1880971851 |
| 5 | independent-ppo | MB556 ↔ MB190 | 2615 / 4156 | 1456 / 4216 | p1, 1880971887 | p2, 1880971888 |
| 5 | round2-reference | MB79 ↔ MB173 | 2356 / 4326 | 4326 / 4325 | p2, 1880971924 | p1, 1880971925 |
| 5 | round2-reference | MB440 ↔ MB352 | 4136 / 2513 | 2513 / 4136 | p1, 1880971961 | p2, 1880971962 |
| 5 | champion-heuristic | MB187 ↔ MB36 | 3514 / 2314 | 2314 / 2345 | p2, 1880971998 | p1, 1880971999 |
| 5 | champion-heuristic | MB463 ↔ MB215 | 3126 / 6312 | 6213 / 2146 | p1, 1880972035 | p2, 1880972036 |
| 5 | champion-heuristic | MB486 ↔ MB463 | 6324 / 6143 | 1643 / 6314 | p2, 1880972072 | p1, 1880972073 |
| 5 | champion-heuristic | MB10 ↔ MB108 | 2134 / 4315 | 4315 / 2314 | p1, 1880972109 | p2, 1880972110 |
| 5 | champion-heuristic | MB471 ↔ MB216 | 4136 / 2436 | 2436 / 4356 | p2, 1880972146 | p1, 1880972147 |
| 5 | champion-bc-reply | MB215 ↔ MB539 | 2613 / 4316 | 4613 / 4236 | p1, 1880972183 | p2, 1880972184 |
| 5 | champion-bc-reply | MB306 ↔ MB79 | 4126 / 4523 | 4526 / 1426 | p2, 1880972220 | p1, 1880972221 |
| 5 | champion-bc-reply | MB79 ↔ MB427 | 2345 / 2613 | 6412 / 4326 | p1, 1880972257 | p2, 1880972258 |
| 5 | champion-bc-reply | MB438 ↔ MB10 | 2356 / 4215 | 2413 / 4356 | p2, 1880972294 | p1, 1880972295 |
| 5 | champion-bc-reply | MB440 ↔ MB226 | 2643 / 3415 | 3415 / 6324 | p1, 1880972331 | p2, 1880972332 |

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
| MB343 | Weavile | Metagross | Blastoise | Sinistcha | Pelipper | Clefable |
| MB352 | Metagross | Sneasler | Ninetales-Alola | Snorlax | Toxapex | Dragonite |
| MB36 | Dragalge | Grimmsnarl (M) | Incineroar | Sinistcha | Eelektross | Hydreigon |
| MB361 | Charizard-Mega-Y | Glimmora-Mega | Kingambit | Mamoswine | Basculegion (M) | Whimsicott |
| MB362 | Blastoise | Delphox | Incineroar | Sneasler | Sinistcha | Maushold-Four |
| MB381 | Scolipede | Raichu | Sinistcha | Weavile | Ceruledge | Milotic |
| MB390 | Milotic | Sinistcha | Delphox | Sneasler | Kingambit | Raichu-Mega-Y |
| MB4 | Staraptor | Whimsicott | Glimmora | Kingambit | Basculegion (M) | Garchomp |
| MB427 | Pyroar | Aerodactyl | Torkoal | Venusaur | Farigiraf | Sylveon |
| MB428 | Farigiraf (F) | Torkoal (M) | Mawile (F) | Sneasler (M) | Blastoise (M) | Vivillon-Fancy (M) |
| MB438 | Aerodactyl (M) | Mawile (M) | Basculegion-F (F) | Kommo-o (F) | Torkoal (M) | Farigiraf (M) |
| MB440 | Malamar (M) | Maushold-Four | Mawile (F) | Sinistcha-Masterpiece | Whimsicott (M) | Incineroar (M) |
| MB444 | Charizard | Incineroar | Venusaur | Pelipper | Archaludon | Hydreigon |
| MB445 | Toxapex | Annihilape | Incineroar | Garchomp | Venusaur | Charizard |
| MB457 | Gengar | Incineroar | Archaludon | Politoed | Aerodactyl | Kingambit |
| MB462 | Scolipede | Delphox | Incineroar | Sinistcha | Sneasler | Kingambit |
| MB463 | Malamar | Whimsicott | Audino | Dragapult | Chandelure | Overqwil |
| MB471 | Maushold-Four | Blastoise | Sinistcha | Whimsicott | Kingambit | Basculegion |
| MB482 | Blaziken (M) | Meowscarada (M) | Gholdengo | Dragonite (M) | Sylveon (M) | Mudsdale (M) |
| MB486 | Garchomp | Venusaur | Incineroar | Charizard | Toxapex | Annihilape |
| MB51 | Aerodactyl | Blaziken | Garchomp | Metagross | Rotom-Wash | Sinistcha |
| MB539 | Staraptor (M) | Metagross | Farigiraf (F) | Whimsicott (F) | Garchomp (F) | Ceruledge (M) |
| MB556 | Mr. Rime (M) | Raichu (M) | Floette-Eternal (F) | Incineroar (M) | Ceruledge (M) | Sinistcha |
| MB560 | Archaludon | Sneasler | Starmie | Kingambit | Pelipper | Sinistcha |
| MB73 | Swampert | Pelipper | Basculegion (M) | Archaludon | Sylveon | Sinistcha |
| MB79 | Staraptor | Delphox | Maushold-Four | Excadrill | Tyranitar | Sinistcha |

[Locked fixtures](inputs.json) · [Paired scores and replay hashes](selection.json) · [Study report](README.md)
