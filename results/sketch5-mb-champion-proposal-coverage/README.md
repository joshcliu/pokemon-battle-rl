# Can PPO supply a better pair of alternatives against search champions?

Each seed-specific policy trained from the same pooled 128 champion positions. The 64 held positions came from separate rosters. We played 6,112 native terminal continuations. Each of the four policies then played 128 new full games from the native four-Pokémon preview against all five league opponents.

| Two outsider slots | Held independent-draw gain vs original executed move, points [95%] | Full-game score | Difference vs incumbent, points [95%] | Sets changed / offers | New moves played |
|---|---:|---:|---:|---:|---:|
| Original PPO slots, 67.92% incumbent | +0.52 [-1.69, +3.41] | 63.46% | — | 0 / 800 | 0 |
| One deterministic tactical alternative | +5.10 [-0.03, +11.22] | 62.56% | -0.90 [-8.12, +6.42] | 807 / 807 | 84 |
| Mean-return shortlist PPO | +2.03 [-1.35, +6.56] | 60.85% | -2.60 [-8.12, +2.75] | 178 / 797 | 36 |
| Coverage-return shortlist PPO | +1.35 [-1.64, +5.00] | 64.19% | +0.73 [-3.98, +5.44] | 196 / 814 | 30 |

Coverage credit versus average terminal credit changed full-game score by +3.33 points [-1.46, +8.13]. The independent-draw comparison lets a small set of separate continuations pick a move. The live selector still uses the original search and PPO policy.

Selected for frozen evaluation: no challenger.



[Protocol](protocol.md) · [Every training roster, lineup and move](boards.json) · [Branch comparisons](branch-eval.json) · [Full games with native fours](selection.json) · [Exact team matrix](team-matrix.md) · [League verification](verified.json)
