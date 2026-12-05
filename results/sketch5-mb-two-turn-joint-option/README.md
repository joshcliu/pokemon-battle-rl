# Does joint PPO need credit over two turns?

On 1,352 paired native continuations, PPO had another request inside its control window 930 times and changed an additional joint order 317 times. That changed the final result relative to the one-order intervention on 16 draws. Every matched trajectory with identical subsequent commands reproduced the original outcome.

| Held-board rule | Change in win score, points [paired 95%] |
|---|---:|
| Always play one PPO order vs search | +0.16 [-3.57, +3.70] |
| Always play the two-turn option vs search | +0.21 [-3.69, +4.01] |
| Best of search and one PPO order vs search, independent draws | +1.11 [-0.57, +3.24] |
| Best of search, one PPO order and the two-turn option vs search, independent draws | +1.11 [-0.57, +3.24] |
| Extra advantage from offering the two-turn option | +0.00 [+0.00, +0.00] |

The prespecified decision to train the three-choice actor is **stop**. These estimates come from a single matched state per game across 59 held boards.

[Protocol](protocol.md) · [Per-draw outcomes](returns.json) · [Each roster, board, command and lineup](../sketch5-mb-terminal-override/boards.json)
