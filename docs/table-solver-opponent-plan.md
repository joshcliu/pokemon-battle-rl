# Plan: a table-solving opponent for the frozen planner (OPPONENTS.md section 6)

Status: **approved by Carol on Dec 5**, with the defaults below and one change: the style bots also propose the bot's **own** moves, and the table decides each turn how much weight each style's move gets. No PPO selector is trained. A PPO style-gate trained against BC is a possible later extra. Code: `scripts/table_solver_mb.py`, `simulator/table_search.cjs`, `src/pokemon_rl/regret.py`.

## Why this opponent

Every opponent in `results/sketch5-mb-expert-iteration/OPPONENTS.md` so far reacts to the board. None of them predicts our move and answers it. This bot is the first one that does both:

1. It guesses what we are likely to do.
2. It picks a **mixed** strategy against those guesses, so a single prediction of its own move can't be punished.

If the planner has a weakness that shows up only against an opponent that thinks a turn ahead, this test should find it.

## What the bot does each turn

The bot sits in the opponent's seat, the same slot the style bots used (`match.opponent.order`). It picks its four and its leads with BC's learned preview, the same as sections 1 and 3.

At every decision:

1. **Read its own board.** `projection(view)` runs on the bot's own battle view. The bot knows its own sets exactly. It sees only the open-sheet information about ours.
2. **Sample our hidden sets.** It samples our spreads and our unrevealed bench with the code the planner uses for the opponent: `private_prior(bot roster, public sheet of ours)` and `public_beliefs(view, pos, prior, W)`, run from the bot's side. This gives W sampled worlds, starting at W = 4.
3. **Shortlist 8 of its own joint orders (rows).**
   - **table-bc:** BC's top orders, then diversity filling with the planner's `0.8 × distance` rule.
   - **table-styles:** BC's top order plus each style bot's top order (offense, preserve, guard, tempo), then BC's next orders and diversity filling.

   The table then decides each turn how much weight each style's move gets. Neither version uses our PPO prior or the ES-fitted mechanics weights.
4. **Shortlist 8 likely replies from us (columns).** In each sampled world, a generic player picks our move from an imagined observation that `public_beliefs` builds. The bot never reads our real observation. Columns are pooled across worlds in this order:
   - each player type's top joint order;
   - the simulator's heuristic reply (`chooseModeledMove`);
   - then BC's next most likely joint orders, up to 8 columns.

   There are two candidate player sets:
   - **table-bc:** BC only.
   - **table-styles:** BC plus the four final style bots (`style-bots/style-<name>-2-final/policy.pt`), run on the same imagined observation. The same style bots are used for both the bot's own rows and its guesses about us.
5. **Fill the 8 × 8 table.** For every world and every (row, column) pair, the bot simulates one turn with the planner's Showdown world builder. It then scores the result with the 23-feature win-chance value: 1/0/0.5 if the game ends, otherwise `features(snapshot) @ β`. Each cell is the average over worlds. If a column is illegal in some world, that cell averages only the worlds where it is legal. If a column is illegal everywhere, it is dropped.
6. **Solve and sample.** The bot runs regret matching+ for 2,000 iterations on the table (zero-sum; the bot maximizes its win chance) and samples its order from the averaged row strategy. Sampling uses a generator seeded per game and turn, so games can be replayed.
7. **Fallbacks.** On forced switches, invalid projections, or fewer than 2 rows, the bot plays BC's sampled order, the same fallback the planner uses.

### Fairness (Carol's rule)

- **What the bot never uses:** our PPO policy, any expert-iteration checkpoint, the ES mechanics weights `fitted(seed)`, or our true sets.
- **How it models us:** BC, optionally with the style bots, which are opponents and not part of our planner.
- **Leaf value:** I propose **refitting β on BC-vs-BC games** on the 48 training rosters, with the same 23 features and the same `regress`. This is about 560 games, one short Engaging stage. The existing midgame β was fit on games our pilot PPO played, so reusing it would bring a little of our side into the bot. If the refit's held-out Brier score is worse than the old β's, I will report that and ask before going on.

### Cost

The planner simulates 8 worlds × 8 orders × 3 turns, about 192 turn simulations per move, at about 1 s per move.

The table at W = 4 and depth 1 needs 4 × 64 = 256 turn simulations. That should come to about 1.3 s, plus a few milliseconds for regret matching.

The `check` stage times both on an Engaging node. If the table bot takes more than 2 s per move, the fallback is W = 4 with a 6 × 6 table (144 simulations). That choice is made from training games only.

## Baseline: the search-only mirror

To show that any drop comes from **mixing and anticipation**, not from search alone, the mirror must use the same parts as the table bot except the table:

- **mirror-bc:** the planner's own reply-deep search, run from the opponent's seat with the same rows, worlds and leaf β. Its reply model is the planner's own: one sampled BC reply per world, the heuristic reply in 1 of 4 worlds, then the 3-step continuation. It takes the argmax with no table and no mixing.

  It is literally the planner's search, with BC in place of our PPO prior.

A literal mirror, our round-2 planner in both seats, would differ from the table bot in its prior as well as its method. Then a gap could not be attributed to the table. I suggest leaving it out, or adding it only as context.

## Seeds (correction to the brief)

**992M is not free.** The confirmation lock (`protocol.json`, `simulation_bases.transfer`) used it for the 24,576 transfer games in `confirmation/games.csv.gz`.

Bases in use: 610M, 900M–980M (various), 990M–999M except 996M–998M, which are exploiter and style training.

**981M–989M appear unused** in code and results. I propose:

| Use | Base |
|---|---|
| BC-vs-BC value refit games, training rosters | 987M |
| Training-roster measurement | 988M |
| Reserved-roster measurement | 989M |

The constants go next to the others in `src/pokemon_rl/opponent_panel.py`.

## Stages (all on Engaging, `mit_preemptable`, resumable shards)

1. `check`: one training game per arm.
   - Asserts that the bot never loads a pilot or EI checkpoint.
   - Asserts that the new simulator's "values" operation reproduces `public_reply_search.cjs` exactly.
   - Prints seconds per move for the planner and the bot.
2. `value`: BC-vs-BC training games (base 987M) and the β refit with a held-out Brier check.
3. `train-score`: the planner against **bc, mirror-bc, table-bc and table-styles** on training rosters (base 988M).
   - 512 games per arm: 32 training cells × 2 directions × 2 games (one per seat) × 4 pilot seeds.
   - Reports win rates and behavior: how mixed the bot is (entropy, how often more than one order gets ≥10%), seconds per move, and how often it fell back to BC. Move logs are kept. The "did its columns contain our actual move" metric is dropped: the bot's commands and ours are written in different formats, and matching them reliably is not worth it.
4. **Pick rule, fixed now:** whichever of table-bc and table-styles has the lower planner win rate on training games. On a tie within 1 point, take table-bc, the simpler one.
5. `score`: reserved rosters, base 989M, measurement only.
   - Arms: **bc, mirror-bc, and the chosen table bot**, 2,048 games each in the section 1–4 layout (4 games per direction per cell per pilot seed 2–5).
   - Nothing is tuned or chosen from these games.
6. `report`: planner win rate with a 95% crossed-bootstrap interval, the change vs mirror-bc and vs bc on the same games, and the behavior profile. The result goes into OPPONENTS.md as section 6.

**Rough compute:**
- Training-roster stage: 4 × 512 games.
- Reserved stage: 3 × 2,048 games.
- At about 2 s per turn for both seats and about 15 turns per game, that is about 140 CPU-hours, a few hours on one 96-CPU node.

## Files

| File | What it is |
|---|---|
| `simulator/table_search.cjs` (new) | Versioned copy of `public_reply_search.cjs` plus a `table` operation. The frozen file is left untouched. |
| `src/pokemon_rl/regret.py` + `tests/test_regret.py` (new) | Regret matching+. Tests: rock-paper-scissors and matching pennies give uniform play; a dominated row gets zero weight. Pure numpy, runs locally in under 1 s. |
| `scripts/table_solver_mb.py` (new) | The bot (`installer(arm)` like `style_bots_mb.py`) and the stages above. Reuses `ei.play_games` and `move_log`. |
| `scripts/engaging/table.sbatch` (new) | Modeled on `exploit.sbatch`. |
| `src/pokemon_rl/opponent_panel.py` | The three seed constants. |
| `results/sketch5-mb-expert-iteration/table-solver/` | Results. Nothing is written under `confirmation/`. |

Nothing runs on the Mac. That includes the smoke test, which runs as `STAGE=check` on Engaging. The only exception is the tiny regret-matching unit test, which is pure numpy and plays no games. Say if you want even that run only on Engaging. Nothing is committed unless you ask.

## Decisions for Carol

1. Approve the plan as written?
2. Seeds: 987M, 988M and 989M instead of 992M?
3. Leaf value: refit on BC-vs-BC games (recommended), or reuse the existing midgame β?
4. Mirror: mirror-bc only (recommended), or also the literal planner-vs-planner?

## Change after the training-roster run (Dec 5)

The first table bots used 4 worlds and a 1-turn lookahead, while the mirror uses 8 worlds and a 3-turn lookahead. That made the comparison confounded.

At Carol's request, two deep arms were added, **table-bc-d3** and **table-styles-d3**. They use 8 worlds and the mirror's 3-step lookahead with weights 0.45/0.30/0.25. After the joint turn, both sides continue with the same heuristic play the planner's forecast uses.

- **The pick rule now chooses between the deep arms,** with the same tie margin.
- **The 1-turn results stay recorded:** `table-solver/train.csv`, rows table-bc and table-styles.
- **Cost:** the deep bots are about 6× costlier per move, roughly 3–4 s rather than 0.6 s. That is over the original 1 s target, which Carol chose to exceed.
