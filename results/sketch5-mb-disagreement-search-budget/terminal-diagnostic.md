# Do the extra simulated worlds pick the better move?

Of 134 earlier training-roster disagreements, the four-world pilot disputed a move on 91. On 73 boards it nominated the same two physical orders for which four independent paired terminal outcomes were already available. The two budgets chose different winners on 10 of these boards. Each search spent 64 slots.

| One-decision comparison | Mean terminal gain, points [95%] |
|---|---:|
| Uniform vs linear move | +0.68 [-1.03, +3.08] |
| Targeted vs linear move | +0.68 [-1.03, +3.08] |
| Targeted vs uniform | +0.00 [+0.00, +0.00] |

Each retained board is weighted equally. Intervals resample boards. The labels use the linear policy after the single forced move. They come from the earlier training study and are accessed only for this diagnostic. A four-world pilot can choose a different pair from the archived eight-world chooser.

[Full-game evaluation](README.md) · [Single-position results](terminal-diagnostic.json)
