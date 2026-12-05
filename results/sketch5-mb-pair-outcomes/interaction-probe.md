# Supplementary diagnostic of partner-dependent choices

Before any new league or final tactical scores are available, take the first 60 of the 120 held-back training-pool fixtures. Reuse the two earlier orders and their four terminal draws. Change the partner’s command to a second legal option that works with both original choices. Among the feasible options choose the one with the highest worse-of-two parent score. From exactly the same root and random draws, play the two new orders to terminal outcome. Reproduce the first recorded outcome as a replay check. All four cells share the same hidden simulator world and continuation policy.

When both conditional comparisons have strict empirical winners, count positions where changing the partner reverses which focal command is better. For those positions report how often each model gets both preferences right, and report the sample size. Also compare the sign of the double difference in joint logits with the sign of the double difference in measured terminal win scores. Treat the probe as exploratory because each cell has four continuations. Use none of its outcomes for training, checkpoint selection or adjustments.

