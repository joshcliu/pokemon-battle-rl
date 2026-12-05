# Search-conditioned PPO training recovery

The original 16,384-decision training process stopped when the simulated BC-reply opponent proposed two incompatible pass commands inside a hypothetical forecast. The resumed training process reused completed rollout shards, model updates and optimizer states. A training-only adapter recognizes this specific double pass and uses the archived planner fallback for an unavailable forecast. The adapter logged one occurrence. All four seeds completed update eight and the resumed training process exited with status 0. The official league evaluator uses the original forecast implementation.

[Recovery adapter](../../scripts/resume_mb_search16.py) · [Training protocol](protocol.md)

