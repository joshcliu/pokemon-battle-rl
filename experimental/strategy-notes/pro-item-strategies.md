# How top players use held items, and what it means for our bot

*Research notes, Dec 5, 2026. A companion to [pro-doubles-strategies.md](pro-doubles-strategies.md). The analysis in section 5 only re-reads games already played; nothing new was played or trained.*

In Regulation M-B every Pokémon holds an item, and no two Pokémon on a team may hold the same one ("item clause"). All 64 of our rosters follow that rule. The item is fixed before the battle starts. The only in-battle item decision is **when to Mega Evolve** (one Mega per battle). So "optimizing items" splits into three questions:
1. Which item each Pokémon should hold. This is teambuilding, and in our project the rosters are given.
2. How items change the right move in battle. This is where the planner can improve.
3. How to work out an opponent's item. In our setup that's already solved, because team sheets are open (section 4).

**About the sources.** The best player-written page is Wolfe Glick's [vgcguide: Items](https://www.vgcguide.com/items), from the Sword and Shield era (Glick won the 2016 World Championship). Other sources:
- the official Pokémon.com articles [The Incredible Importance of Items](https://www.pokemon.com/us/strategy/the-incredible-importance-of-items) and the [Regulation M-B overview](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview) (2026);
- a few fan guides, marked as weaker evidence.

Bulbapedia and the Pokémon Zone usage page refused automated reads, so there are no M-B item-usage percentages here. All text is paraphrased.

---

## 1. What each common item is for

Glick sorts items into four jobs: **recovery**, **more damage**, **less damage taken** and **support**. How good an item is depends mostly on the Pokémon holding it ([vgcguide: Items](https://www.vgcguide.com/items)).

| Item | Job | Plain-language role | Example |
|---|---|---|---|
| **Focus Sash** | Less damage | From full HP, the holder survives any single hit with 1 HP. It's used up after one use. Best on fast, frail Pokémon that would otherwise be knocked out in one hit. | Sneasler with Sash and Fake Out: it can't be removed on turn 1, so it gets its Fake Out off. (On 5 of our 16 reserved rosters, Basculegion or Sneasler hold a Sash.) |
| **Choice Scarf** | More damage (speed) | Speed ×1.5, but the holder is locked into the first move it picks until it switches out. It's the only item that raises Speed. | Scarf Basculegion outspeeds Pokémon that would normally move first and fires Last Respects. |
| **Choice Specs / Band** | More damage | Special or physical Attack ×1.5, with the same move lock. Choice users usually skip Protect, since Protect would lock them. | Glick's example: Specs Kyogre's Water Spout in rain. |
| **Life Orb** | More damage | All attacks ×1.3 (about +30%), and the holder loses 10% of its max HP each time it attacks. Unlike Choice items, it lets the holder pick any move each turn. | Life Orb Garchomp or Gholdengo hitting with Rock Slide or Make It Rain (on 10 of our 16 reserved rosters). |
| **Assault Vest** | Less damage | Special Defense ×1.5, but the holder can't use status moves, Protect included. | A bulky attacker that wants to stay in against special attackers. |
| **Sitrus Berry** | Recovery | Heals 25% once when HP falls to half or below. The default defensive item in doubles; Glick says it fits Pokémon that take about 2–4 hits to knock out. | Incineroar's most common item in M-B, per the official overview. |
| **Resist berries** (Chople, Coba, Colbur, Kasib, Roseli, Shuca…) | Less damage | Halve one super-effective hit of a given type, once. | Chople Berry lets a Dark or Steel Pokémon survive one Close Combat. |
| **Leftovers** | Recovery | Heals 1/16 of max HP every turn. Better on Pokémon that stay in 4 or more turns or Protect a lot. | |
| **Booster Energy** | More damage | Activates Protosynthesis or Quark Drive once, boosting the highest stat. | (Not on our M-B rosters.) |
| **Covert Cloak** | Support | Blocks the extra effects of moves: flinch, stat drops, status chances. A partial answer to Fake Out flinch and Icy Wind speed drops. | |
| **Safety Goggles** | Support | Immune to powder moves (Spore, Rage Powder) and weather damage. Glick notes Goggles users ignore Rage Powder redirection. | A Goggles attacker can still target the partner of a Rage Powder user. |
| **Clear Amulet** | Support | Blocks stat drops caused by others, such as Intimidate and Icy Wind. | A physical attacker that doesn't want to lose Attack to Intimidate. |
| **Mental Herb** | Support | Removes Taunt, Encore and similar effects once. | Protects a Trick Room or Tailwind setter from Taunt. |
| **White Herb** | Support | Undoes the holder's own stat drops once. | After Draco Meteor, a Dragonite's Special Attack drop is reset (seen in our logged games). |
| **Rocky Helmet** | Support | An attacker that makes contact loses 1/6 of its HP. | Punishes Fake Out and physical attackers. |
| **Light Clay** | Support | Makes Reflect, Light Screen and Aurora Veil last 8 turns instead of 5. | On 6 of our 16 reserved rosters, on Grimmsnarl (5) or Ninetales-Alola (1). |
| **Weather rocks** (Damp, Heat, Smooth, Icy) | Support | Makes rain, sun, sand or snow last 8 turns instead of 5. | Pelipper with Damp Rock keeps rain going for a Swift Swim partner. |
| **Mega Stones** | More damage | Lets one Pokémon Mega Evolve once per battle: new stats, often a new ability, sometimes a new type. The holder can't carry any other item. | Charizard Y (sun) and Floette (Fairy Aura) are named as top M-B Megas in the official overview. |

**Sources:** [vgcguide: Items (Glick)](https://www.vgcguide.com/items) · [vgcguide: Utility Moves (Glick)](https://www.vgcguide.com/utility-moves) · [Pokémon.com: The Incredible Importance of Items](https://www.pokemon.com/us/strategy/the-incredible-importance-of-items) · [Pokémon.com: Regulation M-B overview (Ugarte, 2026)](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview)

---

## 2. How items change the right move in battle

- **Play around Focus Sash.** A full-HP Sash holder can't be knocked out by one hit, so a "one-hit KO" isn't one. Pros break the Sash with chip damage first: a spread move, a weak hit or a multi-hit move. Or they double-target it, since the second hit lands after the Sash is used. Sash holders often aim to Fake Out or set Tailwind before going down ([vgcguide: Utility Moves](https://www.vgcguide.com/utility-moves); [Pokémon.com M-B overview](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview)).
- **Play around Choice Scarf speed.** A Scarf user moves first against things it would normally be slower than. Speed-order calculations that ignore the Scarf are wrong ([Pokémon.com: items](https://www.pokemon.com/us/strategy/the-incredible-importance-of-items)).
- **Punish the Choice lock.** A Choice user is stuck on one move until it switches. If it's locked into a move your partner resists or is immune to, it's effectively wasting turns. Protecting the target of a locked attack is a strong play. The official M-B overview notes that Kingambit's Sucker Punch is especially good against Scarf users, because they keep attacking.
- **Count Life Orb recoil.** Each attack costs the holder 10% of its HP, so a Life Orb attacker tires itself out over a long game. Its extra damage is what makes one-hit knockouts possible.
- **Remove or block items.** Knock Off removes an item (and does extra damage if there is one). Trick and Switcheroo swap items, for example handing a Choice item to a support Pokémon that then gets locked. Covert Cloak, Clear Amulet, Safety Goggles and Mental Herb each shut off one specific support move (flinch, Intimidate and Icy Wind drops, Spore and Rage Powder, Taunt). The official M-B overview notes that Incineroar doesn't get Knock Off in Champions.
- **Berries change the KO math.** A Sitrus Berry adds 25% HP once the holder is below half, and a resist berry halves one super-effective hit. "Two hits to KO" can become three.
- **Item clause.** Every item is unique on a team, so only one Pokémon can have the Sash or the Scarf. Spotting the holder during team preview tells you which Pokémon to play around.

## 3. When to Mega Evolve

- **Usually on turn 1 or 2.** Mega Evolution happens at the start of the turn, before any moves, and the new stats and Speed apply that same turn. A Mega that waits risks fainting before it ever transforms ([Stratagem Mega guide, fan site](https://stratagem-6yc.pages.dev/en/guides/mega-evolution); [EOG advanced guide, fan site](https://eog.gg/games/pokemon-champions/guides/advanced-guide/)).
- **Mega and Protect on turn 1:** the transformation still happens, so the Pokémon gets its new stats and ability while safe. One M-B Trick Room example has Torterra Protect and Mega Evolve while Farigiraf sets Trick Room ([PlayNews, M-B Trick Room strategies](https://www.playnews.gg/en/guides/pokemon-champions-the-5-trick-room-strategies-dominating-m-b-regulation-july-2026)).
- **Speed tier changes on the turn it happens.** Mega Evolution can move a Pokémon above or below its opponents in speed order, which matters most under Tailwind or Trick Room.
- **Ability changes on entry.** Megas like Charizard Y bring weather when they transform, so Mega timing is also weather timing.
- **Choosing which Mega.** Some teams bring two Mega-capable Pokémon and decide at team preview, based on the matchup.

## 4. How pros work out hidden items, and why it doesn't matter for our bot

In formats with closed team sheets, players look for signs that reveal items:
- the opponent moving first when it shouldn't (Scarf);
- the same move used repeatedly (a Choice item);
- recoil after attacking (Life Orb);
- healing at the end of each turn (Leftovers);
- messages when items activate (Sash, Herbs, berries);
- abilities and moves that reveal items (Frisk, Knock Off, Trick, Poltergeist);
- damage that's too high for the Pokémon's stats (Band or Specs);
- the standard sets most players use ([PokéBase Q&A, 2021](https://pokemondb.net/pokebase/380683/what-are-all-the-ways-to-know-what-item-opposing-pokemon-has)).

Current official VGC uses **open team sheets**, which list each Pokémon's item, ability and moves. Our simulator also runs with open team sheets: `Match` sets them on, and `LocalBattle._consume` reads the opponent's published sets. So **our planner already knows every opposing item**. Item inference isn't a gap for us. What remains hidden is the opponent's exact stat training (EVs), which the planner's belief model samples.

---

## 5. Our existing games, split by item (description only)

[scripts/analyze_mb_item_exposure.py](../../scripts/analyze_mb_item_exposure.py) reuses the loss analysis's within-matchup comparison. It reads the same 38,912 reserved-roster games, from 13 learned opponents. For each item it compares the planner's loss rate in games where the opponent brought a Pokémon holding that item against games where it didn't, within the same matchup and opponent. That holds team strength fixed. The full table is in [loss_by_item.csv](../../results/sketch5-mb-expert-iteration/loss-analysis/loss_by_item.csv), and the script runs in a few seconds.

| Opponent brought… | Rosters with it | Change in planner's loss rate (95% interval) | Same comparison, BC picking a random four |
|---|---:|---:|---:|
| A **Choice Scarf** holder | 5 | **+9.2 points** (+6.7 to +11.5) | — |
| …of which Scarf **Basculegion** | 4 | +10.4 (+8.0 to +12.9) | +2.0 (−5.6 to +9.6) |
| A **Life Orb** holder | 10 | **+2.8** (+0.9 to +4.7) | **+5.0** (+0.8 to +9.9) |
| …Life Orb, excluding Basculegion | 9 | +2.5 (+0.6 to +4.4) | +6.3 (+1.3 to +11.1) |
| A Focus Sash holder | 11 | −1.2 (−2.8 to +0.6) | |
| A Sitrus Berry holder | 10 | −1.1 (−2.7 to +0.5) | |
| A Mega Stone holder | 14 | +1.6 (−0.8 to +4.2) | |

How to read this:
- **Choice Scarf is mostly the earlier Basculegion pattern.** Four of the five Scarf holders are Basculegion. As with the loss analysis's Basculegion result, the gap mostly disappears when BC picks its four at random. So it is largely a selection effect: opponents bring Scarf Basculegion in exactly the matchups where it's strong.
- **Life Orb is the more interesting lead.** Its gap *survives* the random-preview check, and it isn't driven by Basculegion. It matches a concrete blind spot in the planner's damage estimate (section 6).
- **Caveats.** This is a description of the test set, not an experiment. The table reports about 45 comparisons, so a few will look "significant" by chance. Some single-roster items show large swings in the CSV, for example Black Glasses and Scope Lens, and shouldn't be read as findings. Any idea here has to be tested on training or development rosters first.

## 6. What our planner already sees, what's missing, and what to try

**Already handled:**
- **Items are visible.** Open team sheets show every opposing item.
- **The policy network sees items.** The VGC-Bench observation includes each Pokémon's item as a learned embedding (`policy_player.py` in the VGC-Bench source).
- **The search simulates items exactly.** The look-ahead plays candidate moves in the real Showdown engine. Inside the search, Sash, Scarf, Life Orb, berries, Herbs and Mega Evolution all behave correctly.
- **Mega Evolution is a planner choice.** The `mega` feature in [scripts/mb_mechanics_es.py](../../scripts/mb_mechanics_es.py) scores Mega actions, and the belief code tracks whether the opponent can still Mega Evolve.

**Missing from the hand-built `mechanics` features:**
1. **`power()` ignores damage items.** Life Orb (×1.3), Choice Band and Specs (×1.5), Expert Belt and Assault Vest (×1.5 special bulk) are left out. Damage, knockout and threat estimates are therefore too low for these attackers and too high against Vest holders. This fits the Life Orb pattern in section 5.
2. **`speed()` ignores Choice Scarf.** So `first_strike_damage` and the Trick Room and Tailwind scoring get the speed order wrong against the 5 reserved rosters with a Scarf holder.
3. **`knockouts` ignores Focus Sash.** A full-HP Sash holder is counted as knocked out by a single big hit. The feature should require it to be below full HP, or hit twice.
4. **Resist berries and Sitrus Berry aren't in the knockout math.**
5. **No Choice-lock awareness.** The features don't know a locked opponent can only repeat its last move. That's a cheap, exact piece of information for deciding when to Protect or which target to guard.

**Ideas, cheapest first:**
- **Item-aware features (code only, then the usual evolution-strategies fit and test on training rosters):** add the item multipliers to `power()` and `speed()`, a Sash check to `knockouts`, and a "locked into move X" input to the threat estimate. These are small, exact game rules, much like the Last Respects fix suggested earlier.
- **An item-focused opponent bot:** a style bot rewarded for using its item well. Examples: knocking something out with a Life Orb or Choice-boosted hit, or using a Sash-saved turn for Fake Out or Tailwind. Like the earlier style bots, it would practice against BC and then be measured against the planner.
- **Move-log analysis:** the move logs now being saved (see [pro-doubles-strategies.md](pro-doubles-strategies.md)) record item events ("-enditem", "-item"). Once the full style-bot replay finishes, we can count how often the planner "KOs" a full-HP Sash holder that survives, or attacks into a Choice-locked opponent's resisted move.

## Sources

- Player-written: [vgcguide: Items (Wolfe Glick)](https://www.vgcguide.com/items) · [vgcguide: Utility Moves (Glick)](https://www.vgcguide.com/utility-moves)
- Official: [Pokémon.com: The Incredible Importance of Items](https://www.pokemon.com/us/strategy/the-incredible-importance-of-items) · [Pokémon.com: Regulation M-B overview (Ugarte, Jul 2026)](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview)
- Fan guides (weaker evidence): [Stratagem: Mega Evolution](https://stratagem-6yc.pages.dev/en/guides/mega-evolution) · [EOG: advanced guide](https://eog.gg/games/pokemon-champions/guides/advanced-guide/) · [PlayNews: M-B Trick Room strategies](https://www.playnews.gg/en/guides/pokemon-champions-the-5-trick-room-strategies-dominating-m-b-regulation-july-2026) · [PokéBase: ways to know an opponent's item (2021)](https://pokemondb.net/pokebase/380683/what-are-all-the-ways-to-know-what-item-opposing-pokemon-has)
