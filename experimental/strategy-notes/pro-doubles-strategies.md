# How top players play VGC doubles, and what it means for our bot

*Research notes, Dec 4, 2026. Reading only: no experiments were run.*

This page collects strategy ideas that top VGC players write about and keeps the ones that should still hold for our Regulation M-B bot. For each idea it gives a plain-language explanation, a short example and the sources. The last section maps the ideas onto our planner and opponent bots.

**About the sources.** The most useful source was [vgcguide.com](https://www.vgcguide.com/about-us). It is written by world-level players, including Wolfe Glick (2016 World Champion), Aaron Zheng and Aaron Traylor. Its pages carry no dates, and several examples come from older formats such as Dynamax and Gen 8. The ideas behind them are general. Other sources are Victory Road (2019), Nimbasa City Post (2017), Smogon guides (2011–2015) and official Pokémon.com strategy articles (2025–2026), including the [Regulation M-B overview](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview). Trainer Tower's site did not load (HTTP 530), so its "habits" articles are not covered here. All text is paraphrased.

---

## 1. Team archetypes and how each one wins

| Archetype | How it wins | Its weak point | Example |
|---|---|---|---|
| **Tailwind / hyper offense** | Doubles its own Speed for 4 turns (counting the turn it is set) and knocks out as much as it can inside that window. | It only gets about 3 attacking turns. An opponent that Protects or switches through the window wastes them. Trick Room turns it upside down. | Whimsicott sets Tailwind while Mega Floette fires Light of Ruin. The M-B overview says Floette's recoil makes it work best on Tailwind teams. |
| **Trick Room** | For 5 turns (counting the setup turn) the slowest Pokémon moves first, so slow, heavy hitters attack before anything can touch them. | The setup turn is exposed, so it needs Fake Out or redirection to protect the setter. Taunt stops it. Once the room ends, its slow Pokémon are easy targets. | Farigiraf sets the room while Incineroar uses Fake Out on the most dangerous foe. |
| **Weather (rain, sun, sand)** | Weather boosts one attack type and doubles the Speed of Pokémon with Swift Swim, Chlorophyll or Sand Rush. | It falls apart once the weather setter is gone or the weather is replaced by the opponent's. | Pelipper sets rain so Mega Swampert (Swift Swim) moves first. Mega Charizard Y's sun is the main M-B archetype. |
| **Balance / "goodstuffs"** | Strong individual Pokémon plus support (Fake Out, Intimidate, redirection, a mild speed-control option) that can play many different matchups. Few rely on one combo. | No single overwhelming plan. It wins by making fewer mistakes, and long games favour it. | Incineroar + Garchomp + Kingambit + a Tailwind user. |
| **Setup / "island"** | Protect one Pokémon while it boosts its stats, then let it win almost alone. | In doubles, a Pokémon that applies no pressure can be ignored. The opponent removes its partners and wins 2-on-1. | A Pokémon behind Follow Me uses a stat-boosting move twice. |

Top players usually carry **two kinds of speed control** (for example Tailwind and Icy Wind, or a Pokémon that can set either Tailwind or Trick Room) so that no single answer shuts their team down.

**Sources:** [Smogon, VGC'15 archetypes part 2](https://www.smogon.com/articles/archetypes-vgc-metagame-2) · [vgcguide: Speed Control (Glick)](https://www.vgcguide.com/speed-control) · [vgcguide: Battling against Trick Room (Glick)](https://www.vgcguide.com/battling-against-trick-room) · [vgcguide: "Island" Pokémon (Glick)](https://www.vgcguide.com/island-pokemon) · [Pokémon.com: Regulation M-B overview (Ugarte, 2026)](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview) · [MetaVGC: Tailwind vs Trick Room](https://metavgc.com/guides/vgc-speed-control-tailwind-vs-trick-room)

---

## 2. Core doubles techniques

### 2.1 Fake Out pressure
**What it is.** Fake Out always moves first and makes its target flinch, so the target skips its turn. It only works on the first turn after the user comes in. Most turns it effectively trades your partner's turn for one of the opponent's moves.
**How pros use it.** They use it to cover a partner's Tailwind or Trick Room, or to stop the most dangerous attacker for a turn. Then they switch the Fake Out user out (often with U-turn or Parting Shot) so it can come back in and use Fake Out again.
**Example.** Turn 1: Incineroar uses Fake Out on the foe's Trick Room setter while Whimsicott sets Tailwind. Ghost types, Inner Focus, Protect and Psychic Terrain all block Fake Out.
**Sources:** [vgcguide: Utility Moves (Glick)](https://www.vgcguide.com/utility-moves) · [Smogon BW doubles guide](https://www.smogon.com/resources/competitive/bw/double_battles) · [Pokémon.com: Regulation H top threats (Ugarte, 2025)](https://www.pokemon.com/us/strategy/the-top-threats-of-pokemon-scarlet-and-pokemon-violets-regulation-set-h)

### 2.2 Protect and Protect reads
**What it is.** Protect blocks almost every move for one turn. It is on nearly every Pokémon.
**How pros use it.**
- To make the opponent waste an attack on it, or to protect one Pokémon while its partner acts (Tailwind, Fake Out, a KO).
- To run down a field timer: protecting both Pokémon during the opponent's Tailwind or Trick Room spends one of its few turns.
- To scout: a double Protect on turn 1 shows what the opponent intended.

**The costs, which pros stress.**
- Each Protect gives the opponent a free turn to set up, switch or aim both attacks at your other Pokémon.
- Protecting twice in a row succeeds only about a third of the time.
- Very bulky supports often skip Protect.

The guide's main question is what the *next* turn looks like after you Protect.
**Example.** A Pokémon's partner is about to be double-targeted. It Protects, the partner takes the KO, and the opponent's two attacks into the Protect are wasted.
**Sources:** [vgcguide: Protect (Glick)](https://www.vgcguide.com/protect) · [vgcguide: Protect in battle (Zheng)](https://www.vgcguide.com/protect-in-battle) · [Victory Road: singles vs doubles (2019)](https://victoryroad.pro/2019/08/28/differences-singles-doubles/) · [Victory Road: Vancouver report (2023), double Protect to scout](https://victoryroad.pro/2023/03/28/abdullah-mohayyuddin-vancouver-report/)

### 2.3 Redirection (Follow Me, Rage Powder)
**What it is.** For one turn, every single-target attack the opponent aims at your side goes to the redirecting Pokémon instead. Spread moves are not redirected. Rage Powder also fails against Grass types, Overcoat and Safety Goggles.
**How pros use it.** To keep a setup Pokémon or a Trick Room setter safe for the one turn it needs. Common answers are spread moves, Taunt and attacking the redirector itself.
**Example.** Maushold uses Follow Me (with Friend Guard) so Annihilape can't be hit directly. In M-B, Mega Scovillain runs Rage Powder.
**Sources:** [vgcguide: Utility Moves (Glick)](https://www.vgcguide.com/utility-moves) · [Faraway Island: guide to redirection (2016/17)](https://farawayisland.blogspot.com/2017/04/follow-my-lead-guide-to-redirection-in.html) · [Pokémon.com: Regulation H top threats](https://www.pokemon.com/us/strategy/the-top-threats-of-pokemon-scarlet-and-pokemon-violets-regulation-set-h)

### 2.4 Focus fire, double-targeting and spread damage
**What it is.** A spread move hits both foes at 75% power each, so about 150% total damage. Focus fire (double-targeting) means both your Pokémon attack the same foe.
**The rule of thumb.**
- Double-target when the two attacks together secure a KO that neither gets alone, especially on the opponent's most dangerous Pokémon.
- Spread damage is better when no KO is available, or when Protect, redirection or a Focus Sash makes single attacks unreliable.
- The risk of double-targeting: if the target Protects or switches, both attacks are wasted.

**Example.** Two attackers each take 60% from the foe's Garchomp. Hitting it together removes it this turn. Splitting the attacks leaves both foes alive.
**Sources:** [Victory Road: singles vs doubles](https://victoryroad.pro/2019/08/28/differences-singles-doubles/) · [Smogon BW doubles guide](https://www.smogon.com/resources/competitive/bw/double_battles) · [vgcguide: Pressure (Traylor)](https://www.vgcguide.com/what-is-pressure)

### 2.5 Speed control and when to set it
**What it is.** Speed control means changing who moves first. The tools are Tailwind, Trick Room, Speed-lowering moves (Icy Wind, Electroweb), paralysis, priority moves and Speed-doubling weather.
**When pros set it.**
- On the turn the opponent can't punish it, often under Fake Out or redirection cover.
- Only when the team's attackers actually benefit.
- Not when the timer would run out before those attackers are in place.

**Countering it.** Protect or switch to burn the opponent's turns. Don't always knock out the setter on turn 1: a bulky setter left on the field can waste the opponent's turns. Keep a plan for when the timer ends.
**Example.** Against Dusclops + Indeedee, Glick suggests *not* KOing Indeedee right away. Its weak attacks waste the Trick Room turns.
**Sources:** [vgcguide: Speed Control](https://www.vgcguide.com/speed-control) · [vgcguide: Battling against Trick Room](https://www.vgcguide.com/battling-against-trick-room) · [Sportskeeda: Tailwind](https://sportskeeda.com/pokemon/pokemon-vgc-tailwind-how-use-tips-counters)

### 2.6 Switching and pivoting
**What it is.** You withdraw a Pokémon and send in another from the back. "Pivot" moves like U-turn, Parting Shot and Volt Switch attack or debuff and then switch.
**How pros think about it.**
- A switch is worth it when it improves *next* turn's position, uses a field effect already in play, or saves a Pokémon the game depends on.
- The incoming Pokémon takes a hit and deals no damage, so frequent switching costs tempo.
- Before switching, ask what the opponent's worst-case move is and whether they would really choose it.

**Example.** With Trick Room already up, a fast lead switches out so a slow sweeper can use the remaining turns.
**Sources:** [vgcguide: Switching (Zheng)](https://www.vgcguide.com/switching) · [Nimbasa City Post: Greensboro winner's report (2019)](https://www.nimbasacitypost.com/2019/03/dream-come-true-1st-place-greensboro.html)

### 2.7 Intimidate cycling
**What it is.** Intimidate lowers both foes' Attack by one stage each time its user enters. Switching the user out and back in ("cycling") applies it again, and Parting Shot or U-turn makes this cheap. In M-B, Mega Scrafty gets a second Intimidate by Mega Evolving.
**Why it matters.** Physical attackers lose about a third of their damage per stage. Several stacked Intimidates can neutralise a physical team.
**Example.** Incineroar enters (−1 Attack on both foes), uses Fake Out, then Parting Shot next turn. It comes back two turns later for another −1.
**Sources:** [Nimbasa City Post: Yveltal/Groudon core analysis (2019)](https://www.nimbasacitypost.com/2019/02/vgc-2019-moon-series-core-analysis-1.html) · [Nimbasa City Post: Prague report (2018)](https://www.nimbasacitypost.com/2018/04/an-american-invasion-into-prague.html) · [Pokémon.com: Regulation M-B overview](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview)

### 2.8 Positioning and "pressure"
**What it is.**
- "Pressure" means a Pokémon threatens to KO or cripple something, so the opponent must react to it.
- Proactive moves (damage, KOs, speed control, status) push your plan forward. Reactive moves (Protect, switches, healing) only answer threats.
- Good positioning means each Pokémon on the field threatens something.
- A Pokémon that threatens nothing (an "island") can be ignored.

**Example.** Sleep Powder pressures *both* foes at once, which makes it strong in doubles even though it deals no damage.
**Sources:** [vgcguide: Pressure (Traylor)](https://www.vgcguide.com/what-is-pressure) · [vgcguide: "Island" Pokémon (Glick)](https://www.vgcguide.com/island-pokemon)

---

## 3. Team preview and lead selection

Both players see all six of the other's Pokémon, then each brings four and picks two to lead. Pros go through these steps:

1. **Read the opponent's team.** Find its speed control, weather, obvious combos, its strongest attackers, its likely Mega, and any Pokémon that can win alone if ignored.
2. **Work backwards.** Drop your Pokémon that contribute little in this matchup.
3. **Answer every threat.** Make sure your four have an answer to each opposing Pokémon that could be brought.
4. **Lead with a purpose.**
   - Guess the opponent's most likely leads and pick a pair that handles them.
   - Avoid leading two pure supports.
   - Avoid exposing your main win condition on turn 1 if the opponent's lead beats it.
5. **Plan turn 1 against several possible leads, plus a fallback** for when the first turn goes badly.
6. **In best-of-3, adjust between games** based on what you saw.

The official M-B roundtable-style articles describe the same scan: weather first, then speed control, then setup moves.

**Example.** The opponent shows Whimsicott (Tailwind) and Charizard. You keep your Trick Room setter and Fake Out user in the four, so their Tailwind can be blocked or reversed.
**Sources:** [vgcguide: Team Preview (Zheng, Traylor)](https://www.vgcguide.com/team-preview) · [vgcguide: Analyzing your opponent's teams (Zheng)](https://www.vgcguide.com/analyzing-your-opponents-teams) · [vgcguide: What is a game plan? (Zheng)](https://www.vgcguide.com/what-is-a-game-plan) · [Nugget Bridge: a preview to team preview](https://nuggetbridge.com/articles/a-preview-to-team-preview-in-vgc)

---

## 4. Endgame and win-condition thinking

**Win condition.** This is the Pokémon or plan that actually closes the game. Pros decide early which Pokémon that is, then protect it from chip damage until its moment comes. For example, a Trick Room team keeps its slow attacker healthy until the room is up.

**Count the turns.** Tailwind lasts 4 turns including the setup turn, so about 3 useful turns. Trick Room lasts 5 including setup. Pros count down the timer and plan what happens when it ends: which of their back Pokémon can still win once speeds return to normal?

**Sacrifice on purpose.**
- A Pokémon with 1 HP still hits as hard as a healthy one. If it can come back in safely later, keep it alive.
- If it can't, let it faint where that helps. Its fainting gives a free, safe switch-in for the Pokémon that matters. Staying in can also run down an opponent's field timer.
- Leaving an Intimidate user in the back means its ability fires again when it returns.

**Example.** On turn 5 of the opponent's Trick Room, you Protect with your fast win condition and let your damaged support take the KO. Next turn the room ends and your fast attacker moves first against two weakened foes.

**Make the endgame safe, not lucky.** Removing the opponent's only answer to your win condition, or leaving them with only weak attackers, tends to give endgames that are won almost every time. Pros predict an exact opponent action only when ahead (a wrong guess still leaves them winning) or when every safe line already loses.

**Sources:** [vgcguide: What is a game plan?](https://www.vgcguide.com/what-is-a-game-plan) · [vgcguide: 1 HP is infinitely more than 0 HP (Glick)](https://www.vgcguide.com/1-hp-is-infinitely-more-than-0-hp) · [vgcguide: Predictions (Zheng)](https://www.vgcguide.com/predictions) · [vgcguide: Consistency (Glick)](https://www.vgcguide.com/consistency) · [MetaVGC: Tailwind vs Trick Room](https://metavgc.com/guides/vgc-speed-control-tailwind-vs-trick-room)

---

## 5. Mistakes that separate strong and average players

- **Protecting too much.** Every Protect is a free turn for the opponent. Repeated Protects usually fail. ([vgcguide: Protect in battle](https://www.vgcguide.com/protect-in-battle))
- **Switching too much.** Each switch deals no damage and takes a hit. ([vgcguide: Switching](https://www.vgcguide.com/switching))
- **Over-predicting.** Committing to one guess when a move that works against everything was available. ([vgcguide: Predictions](https://www.vgcguide.com/predictions), [vgcguide: Consistency](https://www.vgcguide.com/consistency))
- **Thinking only about this turn.** Ignoring where the board will be after the Protect, KO or switch. Ignoring what happens when the speed-control timer ends. ([vgcguide: What is a game plan?](https://www.vgcguide.com/what-is-a-game-plan))
- **Bringing "islands".** Bringing Pokémon that threaten nothing and can be ignored. ([vgcguide: "Island" Pokémon](https://www.vgcguide.com/island-pokemon))
- **Throwing away low-HP Pokémon,** or holding onto them when they can never come back in safely. ([vgcguide: 1 HP](https://www.vgcguide.com/1-hp-is-infinitely-more-than-0-hp))
- **Relying on low-accuracy moves** when a miss loses the game. ([vgcguide: Consistency](https://www.vgcguide.com/consistency))
- **Not knowing Speed stats.** Misremembering who outspeeds whom, and spending turns on your own plan instead of anticipating the opponent's. (Trainer Tower forum threads, e.g. [Not improving](https://forums.trainertower.com/threads/not-improving.260/). Forum posts, so weaker evidence.)

---

## 6. Usage snapshot (context only)

On Pikalytics' [Champions preview data](https://www.pikalytics.com/pokedex/championspreview) (frozen May 2026, not the final M-B meta), the most used Pokémon were:

| Pokémon | Usage |
|---|---:|
| Incineroar | ~48% |
| Sneasler | ~29% |
| Sinistcha | ~27% |
| Archaludon | ~24% |
| Whimsicott | ~22% |
| Pelipper | ~19% |
| Garchomp | ~19% |
| Farigiraf | ~18% |

Incineroar's most common move was Fake Out, followed by Parting Shot.

The picture is that Fake Out + Intimidate support, Tailwind, and rain/sun are everywhere. That matches the ideas above. Our 64 M-B rosters come from VGC-Bench, not from this ladder, so treat these numbers only as background.

---

## 7. What this means for our project

### 7.1 What we already capture

The planner adds 16 hand-built `mechanics` features to the PPO policy's scores ([scripts/mb_mechanics_es.py](../../scripts/mb_mechanics_es.py)). They are scored per action pair, so the two slots are judged together.

| Pro idea | Where we have it |
|---|---|
| Focus fire for KOs, no wasted overkill | `knockouts` and `hp_removed` are summed over both slots, so a double-target that secures a KO scores well. `overkill` penalises damage past a foe's remaining HP. Spread moves are scored at 75% per target. |
| Moving first matters | `first_strike_damage` counts damage dealt before the target can act. It uses Speed, Tailwind, Trick Room, priority and weather Speed abilities. |
| Fake Out | `fake_out` is 1 when Fake Out will work (first turn, and the target has no Inner Focus or Shield Dust). |
| Protect, and not Protecting twice | `protect_threat` scales with how much damage is aimed at the Pokémon. `repeat_protect` penalises consecutive Protects. |
| Speed control set at the right time | `speed_control` rewards Tailwind or Trick Room only when it helps (when most foes are faster or slower) and flips the sign inside Trick Room. Icy Wind and Electroweb are included. |
| Switch for position, not for fun | `switch_advantage` compares the threat to the current Pokémon with the threat to the incoming one. `voluntary_switch` charges a cost for switching when not forced. |
| Don't hit your partner | `ally_damage` and `friendly_target`. |
| Setup when it's safe; status; healing | `setup` is scaled by HP and by boosts already gained. `status` covers Spore, Will-O-Wisp, Thunder Wave and Yawn. `recovery`. |
| Look ahead one turn | Handled by the short search on top of the features. |

**Opponent bots already tested** ([OPPONENTS.md](../../results/sketch5-mb-expert-iteration/OPPONENTS.md)):
- **Pure offense:** the offense style bot.
- **Preservation:** the preserve style bot.
- **Protect while the partner attacks:** the guard style bot.
- **Speed control plus Fake Out:** the tempo style bot.
- **Different team previews:** BC with a learned, random or listed four.
- **Exploiters:** trained only to beat the planner (a harder rerun is pending).

None of these lowered the planner's win rate reliably.

### 7.2 What we don't capture yet: candidate planner features

These are ideas, not results. Following the loss analysis's rule, anything here would have to be built and tested on **training or development rosters**, never tuned on the reserved games.

1. **Turns left on Tailwind or Trick Room.** Our features only know whether Tailwind or Trick Room is *on*, not how many turns it has left. Pros count the timer. Two possible features:
   - "this Protect or switch burns one of the *opponent's* Tailwind or Trick Room turns" (stalling the timer);
   - "don't set our own speed control when our attackers can't use it before it ends".

   This fits finding 3: losses are long games, where timers run out and reset.
2. **Last Respects grows during the game.** The `power` function fixes Last Respects at 50 base power. It actually gains 50 for each fainted ally. In long games an opponent's Basculegion therefore hits much harder than our features assume, so `protect_threat`, `switch_advantage` and `threat` all underrate it. The loss analysis found that the planner loses more often when the opponent brings Basculegion (partly a selection effect). It also found that losses run long. This mismatch is a concrete, checkable hypothesis: count fainted Pokémon from the battle state and use the true base power.
3. **Protect the win condition, sacrifice the rest.** Nothing in the features knows which of our Pokémon is the one that wins the endgame. One option is a feature that values keeping our best remaining attacker against the opponent's remaining team healthy and out of danger. Another is a feature that values a "free switch" after a deliberate faint. This targets long, grinding losses directly.
4. **Intimidate and other switch-in abilities.** `switch_advantage` ignores abilities. A switch that brings Intimidate back in is worth more against a physical team. So is Parting Shot or U-turn on a Fake Out user, which re-arms Fake Out.
5. **Redirection and Wide Guard awareness.** If a foe can use Follow Me or Rage Powder this turn, a single-target attack on its partner may be wasted. Spread moves, Taunt, or hitting the redirector are the pro answers. The same logic applies to Wide Guard against our spread moves. *Partly covered already:* the look-ahead search plays each candidate move in the real Showdown simulator (`simulator/public_reply_search.cjs`) against sampled opponent replies, so redirection and Wide Guard are simulated correctly whenever those replies are sampled. Only the hand-built features are blind to them, and without move logs we can't tell how often the search catches them.
6. **Don't double into a likely Protect.** Pros avoid putting both attacks on a target that is likely to Protect, for example one that didn't Protect last turn and is under heavy threat. A feature could discount a double-target when the target's Protect is available and the target's "threat" is high. This is the mirror of our own `protect_threat`.
7. **Preview: answer every threat and drop "islands".** The planner's preview is fixed per matchup and seed. A preview check based on the pro steps in section 3 could be tried on training rosters. The steps are: every opposing Pokémon has an answer among our four, and no Pokémon in the four threatens nothing. Since losses concentrate in weaker-team matchups, better preview is one of the few levers left for those games.

### 7.3 Candidate opponent bots

The style bots we already have showed that a style can transfer to new teams without making the bot harder. So these are worth trying only if they target a gap from 7.2:

- **Timer-staller:** a bonus for Protect or switch on turns when the *planner's* Tailwind or Trick Room is active. This tests whether the planner wastes its own speed control.
- **Intimidate cycler:** a bonus for Intimidate activations and pivot moves. This tests whether the planner keeps attacking physically into stacked Attack drops.
- **Redirection + setup:** a bonus for setup moves used while the partner redirects. This tests whether the planner keeps firing single-target attacks into Follow Me.
- **Endgame preserver:** a bonus for keeping the bot's highest-damage Pokémon alive into the last turns. This is aimed at the long-game losses.
- **Turn-1 double Protect scout:** a cheap scripted variant of BC. It checks whether a turn-1 Protect read throws off the planner's look-ahead.

### 7.4 Candidate analyses (no new games needed for the first one)

- **Log moves, not just results.** The loss analysis notes that our logs record only the result, length and leads. Every pro idea above is about *in-game* choices, so the first useful step is to record each turn's actions on future (training-roster) games. With action logs, these questions become simple counting:
  - How often does the planner hit into a Protect?
  - Does it double-target into Protect?
  - Does it set Tailwind with no attacker ready?
  - When does its strongest Pokémon faint?
- **Check the Last Respects hypothesis** (item 2 in 7.2) on training rosters. Compare the predicted and the actual damage of Basculegion's Last Respects late in games.
- **Timer use.** In long games, how many turns of each side's Tailwind or Trick Room produced a KO?

## All sources

- vgcguide.com (Glick, Zheng, Traylor): [About](https://www.vgcguide.com/about-us) · [Protect](https://www.vgcguide.com/protect) · [Protect in battle](https://www.vgcguide.com/protect-in-battle) · [Utility moves](https://www.vgcguide.com/utility-moves) · [Speed control](https://www.vgcguide.com/speed-control) · [Battling against Trick Room](https://www.vgcguide.com/battling-against-trick-room) · [Switching](https://www.vgcguide.com/switching) · [Pressure](https://www.vgcguide.com/what-is-pressure) · [Predictions](https://www.vgcguide.com/predictions) · [Team preview](https://www.vgcguide.com/team-preview) · [Analyzing opponents' teams](https://www.vgcguide.com/analyzing-your-opponents-teams) · [Game plan](https://www.vgcguide.com/what-is-a-game-plan) · [1 HP](https://www.vgcguide.com/1-hp-is-infinitely-more-than-0-hp) · [Island Pokémon](https://www.vgcguide.com/island-pokemon) · [Consistency](https://www.vgcguide.com/consistency)
- Victory Road: [Singles vs doubles (2019)](https://victoryroad.pro/2019/08/28/differences-singles-doubles/) · [Vancouver champion report (2023)](https://victoryroad.pro/2023/03/28/abdullah-mohayyuddin-vancouver-report/)
- Nimbasa City Post: [Pandelis Worlds team analysis (2017)](https://www.nimbasacitypost.com/2017/08/analyzing-successful-defensive-set-up.html) · [Greensboro winner (2019)](https://www.nimbasacitypost.com/2019/03/dream-come-true-1st-place-greensboro.html) · [Core analysis #1 (2019)](https://www.nimbasacitypost.com/2019/02/vgc-2019-moon-series-core-analysis-1.html) · [Prague report (2018)](https://www.nimbasacitypost.com/2018/04/an-american-invasion-into-prague.html)
- Smogon: [BW double battle guide](https://www.smogon.com/resources/competitive/bw/double_battles) · [VGC'15 archetypes part 2](https://www.smogon.com/articles/archetypes-vgc-metagame-2)
- Official Pokémon.com: [Regulation M-B overview (2026)](https://www.pokemon.com/uk/features/pokemon-champions-regulation-m-b-double-battles-overview) · [Regulation H top threats (2025)](https://www.pokemon.com/us/strategy/the-top-threats-of-pokemon-scarlet-and-pokemon-violets-regulation-set-h)
- Others: [Faraway Island: redirection](https://farawayisland.blogspot.com/2017/04/follow-my-lead-guide-to-redirection-in.html) · [Nugget Bridge: team preview](https://nuggetbridge.com/articles/a-preview-to-team-preview-in-vgc) · [MetaVGC: Tailwind vs Trick Room](https://metavgc.com/guides/vgc-speed-control-tailwind-vs-trick-room) · [Sportskeeda: Tailwind](https://sportskeeda.com/pokemon/pokemon-vgc-tailwind-how-use-tips-counters) · [Pikalytics: Champions preview usage](https://www.pikalytics.com/pokedex/championspreview) · [Trainer Tower forum: Not improving](https://forums.trainertower.com/threads/not-improving.260/)
