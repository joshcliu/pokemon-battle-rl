"""Regret matching+ for small two-player zero-sum tables (the table-solving opponent).

Pure numpy, so the unit tests run anywhere. `payoff[r, c]` is the row player's value
(for the table bot: its win chance when it plays row r and we play column c). The row
player maximizes, the column player minimizes.
"""

import numpy as np


def _positive_part(regret):
    pos = np.maximum(regret, 0.0)
    total = pos.sum()
    return pos / total if total > 0 else np.full(len(regret), 1.0 / len(regret))


def solve(payoff, iterations=2000):
    """Approximate equilibrium of a zero-sum matrix game by regret matching+.

    Uses alternating updates and linearly weighted averaging (the usual RM+ recipe).
    Returns (row strategy, column strategy, value of the averaged profile, exploitability),
    where exploitability is the sum of both players' best-response gains (0 at equilibrium).
    """
    a = np.asarray(payoff, dtype=float)
    assert a.ndim == 2 and a.size and np.isfinite(a).all(), "payoff must be a finite matrix"
    rows, cols = a.shape
    r_regret, c_regret = np.zeros(rows), np.zeros(cols)
    r_sum, c_sum = np.zeros(rows), np.zeros(cols)
    for t in range(1, iterations + 1):
        y = _positive_part(c_regret)
        u = a @ y
        x = _positive_part(r_regret)
        r_regret = np.maximum(r_regret + u - x @ u, 0.0)
        x = _positive_part(r_regret)
        v = x @ a  # the column player wants this low
        c_regret = np.maximum(c_regret + y @ v - v, 0.0)
        r_sum += t * x
        c_sum += t * _positive_part(c_regret)
    x, y = r_sum / r_sum.sum(), c_sum / c_sum.sum()
    value = float(x @ a @ y)
    gap = float((a @ y).max() - (x @ a).min())
    return x, y, value, gap


def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())
