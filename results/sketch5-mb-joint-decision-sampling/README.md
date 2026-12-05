# A training sampler that looks for interaction between the heads

Both rules used the same 64 native fitting games and submitted fours. The replay checks reproduced every sampled action equivalence class and terminal result. The second sampler found an eligible turn in 58 games and used 399 extra matched native continuations.

| Sampling rule | Games with an available override | Games with a nonzero three-draw chooser outcome difference | Games where the chooser’s gain depended on the shortlist | Held-draw value of choosing, weighted points |
|---|---:|---:|---:|---:|
| Proposer can change fallback | 23 | 4 | 4 | -0.12 |
| Conditional effect differs across shortlists | 58 | 16 | 15 | -0.88 |

Choosing on two native draws and scoring on the third estimates the opportunity for a state-specific chooser. The sampling change moved that estimate by -0.76 points [-1.54, -0.12]. A missing eligible turn contributes zero. This sample is conditioned on games that supplied an original proposer-training board. Measuring feedback density cannot establish a full-game win-rate gain.

[All team pairings, submitted fours and outcomes](sampling.json) · [Protocol](protocol.md) · [Full-game joint-training comparison](../sketch5-mb-coupled-executed-moves/README.md)
