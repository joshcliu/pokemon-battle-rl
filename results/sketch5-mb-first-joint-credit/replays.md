# Where did coordinating both training targets change play?

The independently trained and two-way-trained pairs submitted identical complete input transcripts on 248 of 256 fixtures. Different transcripts coincided with 3 improved and 0 worsened final outcomes. We reproduced both complete native transcripts for every changed game. A third replay applies only the first different physical order, then gives the battle back to the independently trained policy.

Independent training scored 65.85%. Applying just the first changed move scored 67.03%, and using the jointly trained pair throughout scored 67.03%. The paired single-intervention effect was +1.18 [+0.00, +2.72] points. The additional effect of using the new policy after that was +0.00 [+0.00, +0.00] points.

The table shows the first improved, first worsened and first changed-but-equal fixture in the registered schedule wherever such a fixture exists. Scores use 1 for a win and 0.5 for a draw. Each move pair is in native simulator notation.

| Our roster / opposing roster | Opponent, turn | Our active pair | Their active pair | Independent moves | Two-way moves | Independent / first intervention / two-way |
|---|---|---|---|---|---|---:|
| MB343 / MB508 | round2-reference, 1 | Metagross + Blastoise | Dragonite + Tyranitar | switch Pelipper, move waterspout mega | move protect, move shellsmash mega | 0 / 1 / 1 |
| MB36 / MB245 | released-bc, 2 | Sinistcha + Incineroar | Swampert + Archaludon | move matchagotcha, move flareblitz 2 | move matchagotcha, move throatchop 1 | 1 / 1 / 1 |

[Matched heads](README.md) · [All changed games and native moves](replays.json) · [All rosters and submitted fours](../sketch5-mb-first-disagreement/teams.md)
