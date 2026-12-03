"""Simulator-free pieces of planner-to-policy expert iteration.

The Sketch5 driver lives in `scripts/mb_expert_iteration.py`. Everything here is
plain NumPy/PyTorch so it can be unit-tested without Showdown or VGC-Bench assets.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

# Simulator seeds for expert-iteration training games. No other experiment uses
# 975,000,000–980,999,999; `sim_seed` keeps every (seed, round, game) inside it.
SIM_BASE = 975_000_000
MAX_ROUNDS = 10
MAX_GAMES = 100_000


def sim_seed(seed: int, round_: int, game: int) -> int:
    if not 2 <= seed <= 5:
        raise ValueError(f"training seed {seed} outside 2-5")
    if not 0 <= round_ < MAX_ROUNDS:
        raise ValueError(f"round {round_} outside 0-{MAX_ROUNDS - 1}")
    if not 0 <= game < MAX_GAMES:
        raise ValueError(f"game {game} outside 0-{MAX_GAMES - 1}")
    return SIM_BASE + 1_000_000 * seed + MAX_GAMES * round_ + game


def soft_target(values, prior_gap, temperature: float) -> torch.Tensor:
    """Planner preference over its candidates.

    `values` are backed-up win probabilities and `prior_gap` is the planner's own
    tie-break term, so the target's argmax is exactly the command the planner plays.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    score = torch.as_tensor(np.asarray(values) + np.asarray(prior_gap), dtype=torch.float32)
    return (score / temperature).softmax(0)


def pad_candidates(ids, targets, width: int):
    """Stack ragged candidate lists; padding has id 0 and zero target weight."""
    cand = torch.zeros((len(ids), width), dtype=torch.long)
    weight = torch.zeros((len(ids), width))
    for row, (i, t) in enumerate(zip(ids, targets, strict=True)):
        if len(i) != len(t) or len(i) > width:
            raise ValueError("candidate ids and targets must match and fit the width")
        cand[row, : len(i)] = torch.as_tensor(i)
        weight[row, : len(t)] = torch.as_tensor(t)
    return cand, weight


def distill_loss(logp, cand, target, anchor_logp, kl_weight: float):
    """Cross-entropy to the planner target over the full legal set, plus KL to the anchor.

    logp, anchor_logp: (B, P) normalized log-probabilities, -inf on padding/illegal.
    cand, target: (B, K) candidate indices into P and their target probabilities.
    Probability mass on legal commands outside the shortlist is penalized because
    `logp` is normalized over every legal command, not just the candidates.
    Returns (loss, cross_entropy, kl) averaged over the batch.
    """
    picked = logp.gather(1, cand)
    ce = -(target * picked.masked_fill(target == 0, 0.0)).sum(1)
    legal = anchor_logp.isfinite()
    p_old = anchor_logp.exp()
    diff = (anchor_logp - logp).masked_fill(~legal, 0.0)
    kl = (p_old * diff).masked_fill(~legal, 0.0).sum(1)
    ce, kl = ce.mean(), kl.mean()
    return ce + kl_weight * kl, ce, kl


def in_holdout(round_: int, game: int, fraction: float, salt: str = "ei") -> bool:
    """Deterministic game-level split so positions from one battle never straddle it."""
    h = hashlib.sha256(f"{salt}:{round_}:{game}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < fraction


def weighted_brier(prob, outcome, groups) -> float:
    """Brier score with each game weighted equally regardless of its length."""
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    return float(np.average((np.asarray(prob) - np.asarray(outcome)) ** 2, weights=w))


def assert_disjoint(training, reserved) -> None:
    """Fail if any training roster is also a development or confirmation roster."""
    overlap = sorted(set(training) & set(reserved))
    if overlap:
        raise AssertionError(f"training rosters overlap reserved rosters: {overlap}")


def select_round(base, scored):
    """The locked selection rule: the round with the most development wins, ties to the earlier.

    base: (wins, games) of the round-0 replay; scored: {round: (wins, games)}.
    Returns (round, gain in win fraction over the replay).
    """
    if not scored:
        raise ValueError("no expert-iteration round has development results")
    if any(g != base[1] for _, g in scored.values()):
        raise ValueError("rounds were scored on different numbers of games")
    best = max(scored, key=lambda r: (scored[r][0], -r))
    return best, (scored[best][0] - base[0]) / base[1]
