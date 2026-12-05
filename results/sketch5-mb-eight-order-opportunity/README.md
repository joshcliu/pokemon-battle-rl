# How much value is available in the complete search menus?

Of 1,024 training games, 374 had a first disagreement. Only 8 such positions supplied three or more distinct actions through the four override routes. The frozen chooser could change the physical action on at least one menu in 61 positions.

The independent-draw diagnostic covered 64 training-roster disagreements sampled within seed and opponent. We restored both original menu decisions on each board and verified 192 reference endings under identical randomness. Expanded coverage required 1,461 new terminal endings plus those parity replays. Each choice uses two paired draws per available physical move and is scored on the unused draw.

| Orders available to rollout selection | Mean distinct orders | Gain over original fallback, percentage points [95%] |
|---|---:|---:|
| Original four paths, search tie order | 2.00 | +3.57 [-0.65, +8.22] |
| Complete incumbent menu | 8.00 | +4.82 [-0.49, +10.61] |
| Both complete menus | 9.61 | +5.90 [+0.54, +11.64] |
| Original four paths, original tie order | 2.00 | +3.57 [-0.65, +8.22] |

The complete incumbent menu changed the gain by +1.25 [-2.97, +5.64] points over the narrow routes. Adding the second full menu changed it by +1.08 [+0.00, +3.25] points over the incumbent menu. The two full menus together changed it by +2.33 [-1.94, +6.72] points over the narrow routes.

These gains condition on a first disagreement and measure a single intervention with frozen continuation. The evaluator uses rollout labels even for the test-time choice. A deployable policy must learn those choices from public inputs and play a full game.

[Diagnostic protocol](protocol.md) · [Exact sampled rosters and submitted fours](inputs.json) · [All measured gains](verified.json) · [Full roster names](../sketch5-mb-first-disagreement/teams.md)
