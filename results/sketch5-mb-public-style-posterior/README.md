# Does public history reveal how the opponent plays?

At each turn the estimator predicted the publicly revealed move category before incorporating that turn. The comparison uses the same fitted opponent-specific models. The history model updated their weights from earlier actions. The oracle used the real opponent label. Lower log loss indicates better forecasts.

| Team split | Games | Public orders | Fixed mixture | Earlier public moves | Known identity | History minus fixed, nats [paired 95%] |
|---|---:|---:|---:|---:|---:|---:|
| fit | 320 | 3009 | 0.7164 | 0.7150 | 0.6977 | -0.0014 [-0.0024, -0.0006] |
| held | 80 | 855 | 0.7197 | 0.7166 | 0.7001 | -0.0031 [-0.0049, -0.0015] |

The prospectively locked decision for a live search test is **stop**.

[Protocol](protocol.md) · [Public decisions, predictions and actual lineups](evidence.json) · [Model](model.json)
