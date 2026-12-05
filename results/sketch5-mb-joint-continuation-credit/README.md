# Does the policy that finishes a training battle change which move looks best?

Changing from sampled to deployed greedy decisions after the forced first move changed 65 of 1,374 matched terminal outcomes. It changed the expanded-menu choice on 150 of 1,600 board/split combinations. Those splits share outcomes and are averaged within each of the 80 training-roster boards.

| Candidate moves | Continuation used to choose | Scored with sampled continuation | Scored with deployed greedy continuation |
|---|---|---:|---:|
| Narrow | Sampled | +0.29 pp | +0.34 pp |
| Narrow | Deployed greedy | +0.27 pp | +0.18 pp |
| Expanded | Sampled | +5.98 pp | +5.21 pp |
| Expanded | Deployed greedy | +5.25 pp | +3.67 pp |

Choosing using greedy-continuation labels changed the expanded-menu gain by **-1.54 [-2.71, -0.46] points** against choosing with sampled labels, scoring both on independent draws under the deployed greedy continuation. Under matched greedy continuation, the expanded menu changed estimated opportunity by +3.49 [-0.14, +7.82] points over the narrow menu.

All estimates concern one changed decision. They compare future-outcome-assisted choices on the same root and carry no benchmark score. The emitted policy still has to learn that choice using only public inputs.

[Exact boards and opponent effects](comparison.json) · [Protocol](protocol.md) · [Move-menu diagnostic](../sketch5-mb-selector-menu/README.md)
