# Do actor and critic gradients agree?

Before each actual PPO update, recompute the two gradients separately on six fixed minibatches per checkpoint. Both gradients use the training code's advantage normalization, episode weighting and loss coefficients. The actor gradient includes its KL penalty. Norms and cosines refer to the same trainable transformer block. A negative cosine means a first-order step for one loss points uphill on the other for that minibatch.

| Before update | Minibatches | Median gradient cosine | Opposing gradients | Median value / actor gradient norm |
|---:|---:|---:|---:|---:|
| 1 | 24 | Undefined (zero value gradient) | 0 / 0 | 0.000 |
| 2 | 24 | -0.050 | 15 / 24 | 2.255 |
| 3 | 24 | +0.045 | 11 / 24 | 2.745 |

The zero-initialized value head initially sends no gradient into the encoder. The sign diagnostic concerns individual minibatches and does not by itself establish an effect on game wins.

[Per-seed gradient measurements](gradient-audit.json) · [Matched win rates](README.md) · [Out-of-sample critic calibration](critic-calibration.md)
