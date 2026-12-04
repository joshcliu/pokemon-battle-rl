# Does the planner hold up against different kinds of opponents? (Dec 3–4, 2026)

**Short answer: yes, so far.** The frozen expert-iteration round-2 planner beat every new opponent 80–88% of the time on the 16 reserved rosters, and no opponent lowered its win rate by a reliable margin. Its losses come mostly from matchups where it holds the weaker team, and every opponent finds the same hard matchups.

All measurements below share these rules:
- **Planner:** the frozen round-2 planner with its tournament preview, playing the 16 reserved rosters (`confirmation_a` × `confirmation_b`). Each opponent gets 2,048 games: 4 games per direction per cell per pilot seed (2–5).
- **Training:** every new opponent trained only on the 48 training rosters. Code asserts that the reserved rosters are absent.
- **Seeds:** each test has its own simulator seed base, so no games are reused.
- **Intervals:** 95% crossed-bootstrap. A "change" compares the same games against a reference opponent.
- **Tuning:** nothing was tuned or selected on reserved games. Two training settings were chosen from training games only, as noted below.

## 1. BC with other team previews

Earlier opponents all used BC's learned preview to choose their four Pokémon and leads. This test keeps BC's battle play and changes only the preview. Seed base 994M. [Script](../../scripts/preview_panel_mb.py) · [Results](preview-panel/results.csv)

| BC picks its four by | Planner wins | Change vs BC's own preview |
|---|---:|---:|
| Its learned preview | 84.67% (80.18–89.06) | — |
| Random four, first two lead | 88.57% (84.62–92.29) | +3.91 (−0.88 to +8.84) |
| First four as listed | 85.84% (80.62–90.62) | +1.17 (−4.69 to +6.79) |

BC's own preview is the hardest of the three. The other two make no reliable difference.

## 2. PPO exploiters trained to beat the planner (first try)

**Setup:**
- **Start:** each exploiter starts from the independent PPO (shared seed 2, 262k decisions), the opponent the planner already finds hardest.
- **Training:** PPO with win/loss reward only, learning rate 3e-5, 65k decisions, on training rosters. Seed base 996M for training and 995M for measurement.
- **Targets:** one exploiter trained against the planner's no-search prior, which is fast. The other trained against the full planner with search.

[Script](../../scripts/exploit_planner_mb.py)

| Opponent | Planner wins | Change vs untrained start |
|---|---:|---:|
| Untrained start (independent PPO) | 81.59% (76.90–85.94) | — |
| Exploiter vs prior | 81.05% (75.63–85.69) | −0.54 (−5.03 to +3.66) |
| Exploiter vs full planner | 81.88% (77.29–86.18) | +0.29 (−3.03 to +3.71) |

The exploiters' training win rate did not rise either. Against the prior it went from 39.5% to 34.8%, and against the full planner from 25.4% to 23.0%. **Caveat:** these settings proved too gentle for the style bots (section 3), so this first try may mostly show that the exploiter learned little. Section 4 reruns it harder.

## 3. Style bots: opponents trained with different rewards

Four PPO bots start from the same independent PPO and train against BC on the training rosters. Each gets the win/loss reward plus a per-turn style bonus. Seed base 997M for training and 999M for measurement. [Script](../../scripts/style_bots_mb.py) · [Results](style-bots/reserved-final.csv)

| Bot | Bonus for |
|---|---|
| Offense | Damage and KOs dealt; own losses ignored |
| Preserve | Keeping its own Pokémon healthy and alive |
| Guard | One Pokémon using Protect while its partner attacks |
| Tempo | Setting Tailwind or Trick Room, with extra when the partner uses Fake Out the same turn. Trained only on the 40 training rosters that have a speed-control move. |

**Getting the styles to appear:**
1. **First run** (learning rate 3e-5, 65k decisions, bonus ×1): the bots barely changed how they played. That result is kept in `style-bots/reserved.csv`.
2. **Learning-rate sweep** on the guard bot: 3e-5, 1e-4, 3e-4 and 1e-3, each trained for 262k decisions with the bonus ×3, judged on training games against BC.
   - Every rate produced the style: Protect-plus-attack rose from 0.08 to between 0.28 and 0.38.
   - Win rates fell as rates rose: 3e-5 went 0.578 → 0.482, and 1e-3 fell to 0.169.
   - The rule fixed beforehand (style at least 1.5× its start, win rate within 10 points of its start) picked 3e-5 by 0.4 points. [Sweep](style-bots/sweep-guard-2.csv)
3. **Final setting, chosen after the sweep from training games only:** learning rate 3e-5, 131k decisions, bonus ×3. At that point the guard bot had already doubled its Protect-plus-attack rate (2.3×) without losing strength against BC.

**Planner against the final bots:**

| Opponent | Planner wins | Change vs untrained start | How it played on the reserved rosters |
|---|---:|---:|---|
| Untrained start | 83.69% (79.25–87.99) | — | Protect 0.118, speed control 0.012, attack 0.624 |
| Offense | 80.57% (75.54–85.74) | −3.12 (−8.15 to +1.66) | Attacks a bit more (0.653), Protects less (0.097) |
| Preserve | 82.76% (77.83–87.30) | −0.93 (−6.15 to +3.91) | Protects a bit more (0.135) |
| Guard | 83.64% (79.10–87.79) | −0.05 (−4.98 to +4.64) | Protect 0.214; Protect + attack 0.118 (was 0.053) |
| Tempo | 84.18% (78.76–89.40) | +0.49 (−4.74 to +5.76) | Speed control 0.045 (was 0.012) |

The guard and tempo styles carry over to teams the bots never trained on. Even so, none of the four bots is reliably harder for the planner than the untrained start.

**Caveats:**
- Each style is a single training seed.
- The tempo style can only appear on the 9 reserved rosters that have a speed-control move.

## 4. Harder exploiter — PENDING

The exploiter rerun trains against the **full planner** for 262k decisions at learning rates 3e-5, 1e-4, 3e-4 and 1e-3. The rule, fixed before running, picks the rate whose exploiter won the most over its last 16 training updates (1,024 training-roster games). Only the chosen exploiter is measured on the reserved rosters (base 995M), against the same untrained start.

- **Engaging jobs:**
  - training 31640213, 31640215, 31640217, 31640218
  - pick 31640220
  - measurement 31640222
- **Run:** `STAGE=train,TARGET=planner,LR=<rate>,STEPS=262144`, then `STAGE=sweep`, then `STAGE=measure,LR=chosen` with [exploit.sbatch](../../scripts/engaging/exploit.sbatch).
- **Results (to add):** `exploiter/sweep-planner-2.csv` and `exploiter/reserved-planner-2-lr<rate>.csv`.

## 5. Where the planner still loses

This analysis only describes existing games. It reads 45,056 reserved-roster games and plays nothing new. [Full write-up](loss-analysis/README.md) · [Script](../../scripts/analyze_mb_planner_losses.py)

1. **Losses come mostly from holding the weaker team.** Across the 128 matchups, loss rates range from 0% to 60%, and a quarter of the matchups hold 53% of all losses. The pattern repeats across pilot seeds (r = 0.81) and seats (r = 0.93). It tracks team strength: a roster the planner often loses *with* is one its opponents often lose with too (r = −0.83).
2. **Every opponent finds the same hard matchups.** The 13 learned opponents agree about as closely as noise allows, and none has a trick of its own. Their overall loss rates run only from 11.4% to 19.4%.
3. **Losses are long games, not early sweeps.** Only 14% of losses end within 5 turns, compared with 28% of wins.

**Weaker leads, to test on training rosters before acting on them:**
- The planner loses about 8 points more often when the opponent brings Basculegion. Most of that gap disappears when BC picks its four at random.
- No team trait (Trick Room, Tailwind, Fake Out and so on) clearly separates hard matchups from easy ones.

## What this means

Several opponent types each failed to find a weakness in the planner:
- a different team preview,
- PPO trained only to beat it (first try),
- four distinct play styles.

Its remaining losses look like hard team matchups rather than an exploitable habit. The harder exploiter (section 4) is the strongest remaining test of that claim.
