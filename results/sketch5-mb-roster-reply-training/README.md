# Should we retrain the joint reply model when we change the roster encoding?

Each seed used the same 3,680 fitting decisions. The four checkpoints were tested on the same 996 roster-disjoint decisions, then played from native preview on 64 reciprocal matchups. Both six-order policies use the same number of calls to the BC actor and the same simulation budget.

| Opponent forecast | Negative log likelihood ↓ | Exact joint reply | Full-game score |
|---|---:|---:|---:|
| Alphabetical incumbent | — | — | 60.29% |
| Six orderings, frozen learned correction | 2.169 | 37.93% | 61.58% |
| Six orderings, retrained correction | 2.173 | 38.37% | 61.02% |

Refitting on roster-averaged logits changed full-game score by -0.56 points [-4.46, +3.33] versus freezing the original correction. The interval resamples reciprocal fixture pairs within each opponent.

The retrained challenger fell short of the one-point promotion margin over the better control.

[Protocol](protocol.md) · [Training and validation fours, seeds and fixtures](logits.json) · [Matched full-game outcomes and fours](selection.json) · [Frozen league result](verified.json)
