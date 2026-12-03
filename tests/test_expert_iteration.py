import numpy as np
import pytest
import torch

from pokemon_rl.expert_iteration import (
    SIM_BASE,
    assert_disjoint,
    distill_loss,
    in_holdout,
    pad_candidates,
    sim_seed,
    soft_target,
    weighted_brier,
)

# Simulator seed bases already used by earlier experiments (scripts and protocols).
USED_BASES = [
    410_000_000,
    610_000_000,
    620_000_000,
    670_000_000,
    680_000_000,
    690_000_000,
    760_000_000,
    912_000_000,
    929_000_000,
    941_000_000,
    957_000_000,
    958_000_000,
    965_000_000,
]


def test_sim_seeds_are_unique_and_inside_the_reserved_range():
    seeds = {sim_seed(s, r, g) for s in (2, 3, 4, 5) for r in range(3) for g in (0, 1, 2047)}
    assert len(seeds) == 4 * 3 * 3
    assert all(SIM_BASE <= x < SIM_BASE + 6_000_000 for x in seeds)
    for base in USED_BASES:
        # Earlier experiments add seed * 1e6 + game index (< 1e6) to their base.
        assert not any(base <= x < base + 6_000_000 for x in seeds)


@pytest.mark.parametrize("args", [(1, 0, 0), (2, 10, 0), (2, 0, 100_000), (6, 0, 0)])
def test_sim_seed_rejects_out_of_range(args):
    with pytest.raises(ValueError):
        sim_seed(*args)


def test_soft_target_argmax_is_planner_choice():
    values = np.array([0.52, 0.61, 0.60, 0.40])
    gap = np.array([0.0, -0.02, 0.0, 0.01])
    target = soft_target(values, gap, 0.05)
    assert torch.isclose(target.sum(), torch.tensor(1.0))
    assert int(target.argmax()) == int(np.argmax(values + gap)) == 2
    # Lower temperature sharpens toward the planner's command.
    assert soft_target(values, gap, 0.01)[2] > target[2]
    with pytest.raises(ValueError):
        soft_target(values, gap, 0)


def test_pad_candidates_zero_weight_on_padding():
    cand, weight = pad_candidates([[3, 1], [0, 2, 4]], [[0.7, 0.3], [0.2, 0.3, 0.5]], 4)
    assert cand.tolist() == [[3, 1, 0, 0], [0, 2, 4, 0]]
    assert weight[0, 2:].eq(0).all() and weight[1, 3] == 0
    with pytest.raises(ValueError):
        pad_candidates([[1, 2]], [[1.0]], 4)


def _logp(rows):
    width = max(map(len, rows))
    out = torch.full((len(rows), width), -torch.inf)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=torch.float32).log_softmax(0)
    return out


def test_distill_loss_is_cross_entropy_over_full_legal_set():
    logp = _logp([[0.0, 1.0, 2.0, 0.5], [1.0, 0.0, -1.0, -torch.inf]])
    cand, target = pad_candidates([[2, 0], [1]], [[0.75, 0.25], [1.0]], 3)
    loss, ce, kl = distill_loss(logp, cand, target, logp.clone(), kl_weight=0.5)
    expected = (-(0.75 * logp[0, 2] + 0.25 * logp[0, 0]) - logp[1, 1]) / 2
    assert torch.isclose(ce, expected)
    assert torch.isclose(kl, torch.tensor(0.0), atol=1e-6)
    assert torch.isfinite(loss) and torch.isclose(loss, ce)


def test_distill_loss_penalizes_mass_outside_shortlist():
    cand, target = pad_candidates([[0, 1]], [[0.5, 0.5]], 2)
    focused = _logp([[2.0, 2.0, -3.0, -3.0]])
    spread = _logp([[2.0, 2.0, 2.0, 2.0]])
    ce_focused = distill_loss(focused, cand, target, focused, 0.0)[1]
    ce_spread = distill_loss(spread, cand, target, spread, 0.0)[1]
    assert ce_focused < ce_spread


def test_distill_loss_kl_grows_when_student_moves_and_has_gradients():
    anchor = _logp([[0.0, 0.0, 0.0]])
    raw = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    cand, target = pad_candidates([[2]], [[1.0]], 1)
    loss, _, kl0 = distill_loss(raw.log_softmax(1), cand, target, anchor, 1.0)
    loss.backward()
    assert raw.grad[0, 2] < 0  # gradient descent raises the planner's command
    moved = _logp([[0.0, 0.0, 3.0]])
    assert distill_loss(moved, cand, target, anchor, 1.0)[2] > kl0


def test_holdout_is_deterministic_by_game_and_near_fraction():
    picks = [in_holdout(0, g, 0.2) for g in range(5000)]
    assert picks == [in_holdout(0, g, 0.2) for g in range(5000)]
    assert 0.17 < np.mean(picks) < 0.23
    assert [in_holdout(1, g, 0.2) for g in range(50)] != picks[:50]


def test_weighted_brier_counts_each_game_once():
    prob = [1.0, 1.0, 1.0, 0.0]
    outcome = [1, 1, 1, 1]
    # Game "a" has three perfect positions, game "b" one miss: average is 0.5, not 0.25.
    assert weighted_brier(prob, outcome, ["a", "a", "a", "b"]) == pytest.approx(0.5)


def test_assert_disjoint():
    assert_disjoint(["MB1", "MB2"], ["MB3"])
    with pytest.raises(AssertionError, match="MB2"):
        assert_disjoint(["MB1", "MB2"], ["MB2", "MB3"])


def test_select_round_most_wins_ties_to_earlier_round():
    from pokemon_rl.expert_iteration import select_round

    base = (1740, 2048)
    best, gain = select_round(base, {1: (1777, 2048), 2: (1790, 2048), 3: (1790, 2048)})
    assert best == 2 and gain == pytest.approx(50 / 2048)
    assert select_round(base, {1: (1700, 2048)}) == (1, pytest.approx(-40 / 2048))
    with pytest.raises(ValueError):
        select_round(base, {})
    with pytest.raises(ValueError):
        select_round(base, {1: (900, 1024)})
