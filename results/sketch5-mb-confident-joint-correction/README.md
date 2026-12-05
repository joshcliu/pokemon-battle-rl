# Can a return-trained policy correct confident joint moves?

The correction trained on 77 of 155 fitting boards. Each had four legal combinations with eight matched terminal outcomes each. The trained policy could intervene when the search score favored the best measured pair over the next by more than 0.0479. Both models used the same frozen transformer embeddings, data and search. The second model additionally learned a partner interaction.

Each model played the same 128 full games on 64 new roster pairings in both directions. All five opponents, native fours and four checkpoint seeds were matched.

| Full-game policy | Weighted score | Change vs incumbent, points [paired 95%] | Overrides / eligible decisions |
|---|---:|---:|---:|
| Incumbent | 66.62% | Reference | — |
| Shared individual values | 65.90% | -0.73 [-6.25, +4.06] | 65 / 239 |
| Shared values and partner interaction | 62.73% | -3.90 [-9.58, +1.62] | 67 / 234 |

The partner interaction changed the full-game score by -3.17 points relative to the additive correction, with a paired interval from -7.96 to +1.54.

Neither correction gained a full point over the incumbent for league promotion.

[Protocol](protocol.md) · [Training boards, exact teams and fresh evaluation matrix](inputs.json) · [Per-opponent scores, fours and all outcomes](selection.json) · [Verified result](verified.json)
