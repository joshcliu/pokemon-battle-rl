# Does win-chance reward shaping improve M-B battle play?

No reliable effect at any training length. At 4,096 decisions per seed, PPO with win-chance shaping won 52.00% on held-out teams against 51.17% for unshaped PPO, a paired change of +0.83 points (95% interval −4.00 to +5.37). Longer runs up to 262,144 decisions also stayed within noise.

## Setup

The shaping term is γΦ(next) − Φ(now) with Φ = 2·P(win) − 1. P(win) comes from the planner's 23-feature logistic midgame value for the matching seed, computed on the learner's public view. Terminal Φ is zero, and an invalid projected position reuses the last valid Φ in the same battle. The value weights were fit on 560 games per seed on policy-iteration training rosters only, disjoint from every held-out and confirmation roster. [Protocol](protocol.json)

Everything else copies the PPO arms of the [reward factorial](../sketch5-mb-reward-factorial/README.md): BC initialization, the frozen VGC-Bench BC opponent, seeds 2–5, γ = 0.99, coefficient 0.25 and the same evaluation schedule. The primary outcome is the mean of both held-out roster directions.

## 4,096 decisions per seed

| Reward | Held-out win rate | Change from shaped (95% interval) |
| --- | ---: | ---: |
| Win chance | 52.00% | — |
| Unshaped | 51.17% | +0.83 (−4.00 to +5.37) |
| HP potential | 50.44% | +1.56 (−4.00 to +6.98) |
| Opposing-KO potential | 51.90% | +0.10 (−5.18 to +5.08) |

The comparison arms are the existing factorial runs, paired game for game. [Scores](scores.csv) · [Effects](effects.csv)

## Longer training on Engaging

Unshaped PPO did not bit-reproduce the factorial on Engaging (594–659 of 768 identical outcomes per seed), so the long comparison retrained unshaped and opposing-KO arms with the same code. [Reproduction check](long-reproduction-check.csv)

| Decisions per seed | Unshaped | Win chance | Opposing KO | Win chance − unshaped |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 54.10% | 53.32% | 54.83% | −0.78 (−5.96 to +4.79) |
| 65,536 | 52.88% | 53.66% | 56.05% | +0.78 (−5.66 to +7.57) |
| 262,144 | 55.81% | 53.91% | 54.79% | −1.90 (−8.01 to +4.35) |

Opposing-KO shaping minus unshaped was +3.17 (−2.15 to +8.98) at 65,536 and −1.03 (−7.57 to +5.81) at 262,144 decisions. [Scores](long-scores.csv) · [Effects](long-effects.csv)

Reward shaping changes only the PPO prior of the planner, not its leaf values, so these results do not bear directly on the 85.07% planner.

```sh
# 4,096 decisions: train each seed, evaluate, then compare with the factorial arms.
for s in 2 3 4 5; do uv run python scripts/mb_winprob_shaping.py "$s"; done
uv run python scripts/eval_mb_winprob.py
uv run python scripts/eval_mb_winprob.py --compare

# Long budgets: the reproduction check, then each reward with checkpoints.
for s in 2 3 4 5; do
  uv run python scripts/mb_winprob_shaping.py "$s" --check
  for r in none winprob alive; do uv run python scripts/mb_winprob_shaping.py "$s" --reward "$r" --long; done
done
uv run python scripts/eval_mb_winprob.py --long
uv run python scripts/eval_mb_winprob.py --long --compare
```
