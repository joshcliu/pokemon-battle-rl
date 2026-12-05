# Learning to predict a move’s advantage over search

On the 128 fitting positions, four-fold board-held-out mean squared error was 0.06908 for predicting zero advantage and 0.07305 for the selected public ridge critic. The coefficient was 1.0. The folds share rosters, and model selection uses only those fitting positions.

| Public decision rule | Changes / 80 | Sampled continuation, gain [95%] | Greedy continuation, gain [95%] |
|---|---:|---:|---:|
| Highest predicted advantage | 20 | -1.76 [-6.55, +1.34] pp | -1.76 [-6.38, +1.22] pp |
| Highest advantage minus one bootstrap standard error | 2 | +0.24 [+0.00, +0.73] pp | +0.00 [+0.00, +0.00] pp |

Both rules use the existing public features and apply once at the same held position. These 80 positions motivated the expanded menu. This diagnostic cannot promote a policy to the official benchmark.

[Protocol](protocol.md) · [Individual boards and predictions](effects.json) · [Registered public policy evaluation](../sketch5-mb-expanded-joint-selector/README.md)
