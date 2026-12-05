# Does a public transformer improve the opponent model already guiding search?

Each of four seeds used 1,803 fitting positions. We tested on 449 separate public positions from 64 roster-disjoint fixtures. The sampled worlds gave the revealed action positive probability on 369 positions. Likelihood uses those supported positions. Accuracy uses all 250 positions with both commands visible. Both scores weight the five opponent types as in the league.

| Public predictor | Negative log likelihood ↓ | Exact opposing move-and-target pair |
|---|---:|---:|
| Existing legal reply distribution | 2.120 | 29.17% |
| Learned correction to legal replies | 2.339 | 23.65% |
| Direct neural forecast | 4.307 | 4.63% |

A zero correction reproduced the complete archived action transcript on all ten parity games.

The learned correction missed the prespecified likelihood gate. Full-game evaluation stopped at that gate.

[Protocol](protocol.md) · [Team matrices and seeds](inputs.json) · [Original games and selected fours](worlds.json) · [Four-seed forecast comparison](decision.json) · [Full-game outcomes](selection.json) · [League verification](verified.json)
