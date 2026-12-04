import numpy as np
import pytest

from pokemon_rl.expert_iteration import SIM_BASE
from pokemon_rl.opponent_panel import (
    EXPLOIT_EVAL_BASE,
    EXPLOIT_TRAIN_BASE,
    PREVIEW_BASE,
    TARGETS,
    TRAIN_SLOT,
    checkpoints_crossed,
    episode_advantages,
    preview_lineup,
    random_lineup,
    train_game,
    train_sim,
)

# Bases used before: expert-iteration training 975M (+6M), confirmation 990-992M, heuristic bots 993M.
EARLIER = [(SIM_BASE, SIM_BASE + 6_000_000)] + [
    (b, b + 1_000_000) for b in (990_000_000, 991_000_000, 992_000_000, 993_000_000)
]


def test_new_bases_do_not_overlap_earlier_ones():
    ranges = [
        (PREVIEW_BASE, PREVIEW_BASE + 100_000),
        (EXPLOIT_EVAL_BASE, EXPLOIT_EVAL_BASE + 100_000),
        (EXPLOIT_TRAIN_BASE, train_sim(TARGETS[-1], 5, TRAIN_SLOT - 1) + 1),
    ]
    for lo, hi in ranges:
        for a, b in EARLIER + [r for r in ranges if r != (lo, hi)]:
            assert hi <= a or b <= lo


def test_random_lineup_is_legal_and_fixed_by_seed():
    seen = set()
    for sim in range(500):
        lineup = random_lineup(sim)
        assert len(lineup) == len(set(lineup)) == 4 and set(lineup) <= set("123456")
        assert random_lineup(sim) == lineup
        seen.add(lineup)
    assert len(seen) > 200  # actually varies (360 ordered choices with leads/back split)
    assert preview_lineup("listed", 7) == "1234"
    with pytest.raises(ValueError):
        preview_lineup("bc-native", 7)


def test_training_sims_are_unique_per_slot():
    sims = {
        train_sim(t, s, g) for t in TARGETS for s in (2, 3, 4, 5) for g in (0, 1, TRAIN_SLOT - 1)
    }
    assert len(sims) == len(TARGETS) * 4 * 3
    for bad in [("other", 2, 0), ("prior", 1, 0), ("prior", 2, TRAIN_SLOT)]:
        with pytest.raises(ValueError):
            train_sim(*bad)


def test_train_game_rotates_pilots_and_seats_and_uses_distinct_rosters():
    rosters = [f"t{i}" for i in range(10)]
    games = [train_game("planner", 2, g, rosters, [2, 3, 4, 5]) for g in range(64)]
    assert [g["pilot"] for g in games[:8]] == [2, 3, 4, 5, 2, 3, 4, 5]
    assert {g["side"] for g in games} == {"p1", "p2"}
    # Each pilot meets both seats.
    assert {(g["pilot"], g["side"]) for g in games} == {
        (p, s) for p in (2, 3, 4, 5) for s in ("p1", "p2")
    }
    assert all(g["exploiter_team"] != g["planner_team"] for g in games)
    assert train_game("planner", 2, 5, rosters, [2, 3, 4, 5]) == games[5]


def test_episode_advantages_match_hand_computation():
    adv, ret = episode_advantages([0, 0, 1], [0.1, 0.2, 0.3], gamma=0.9, lam=0.5)
    d = [0 + 0.9 * 0.2 - 0.1, 0 + 0.9 * 0.3 - 0.2, 1 - 0.3]
    expect = [d[0] + 0.45 * (d[1] + 0.45 * d[2]), d[1] + 0.45 * d[2], d[2]]
    np.testing.assert_allclose(adv, expect)
    np.testing.assert_allclose(ret, np.array(expect) + [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        episode_advantages([], [])


def test_checkpoints_crossed():
    marks = (8192, 16384, 32768)
    assert checkpoints_crossed(0, 700, marks) == []
    assert checkpoints_crossed(8000, 8192, marks) == [8192]
    assert checkpoints_crossed(8000, 17000, marks) == [8192, 16384]


def board(own=0.0, foe=0.0, own_ko=0, foe_ko=0):
    return dict(own_deficit=own, foe_deficit=foe, own_fainted=own_ko, foe_fainted=foe_ko)


def test_style_sims_do_not_overlap_and_stay_in_their_base():
    from pokemon_rl.opponent_panel import STYLE_EVAL_BASE, STYLE_TRAIN_BASE, STYLES, style_sim

    sims = {style_sim(s, seed, g) for s in STYLES for seed in (2, 3, 4, 5) for g in (0, 99_999)}
    assert len(sims) == 4 * 4 * 2
    assert all(STYLE_TRAIN_BASE <= x < STYLE_EVAL_BASE for x in sims)
    assert STYLE_TRAIN_BASE > EXPLOIT_TRAIN_BASE + 8 * TRAIN_SLOT


def test_style_game_uses_learner_rosters_and_never_mirrors():
    from pokemon_rl.opponent_panel import style_game

    learner, everyone = ["a", "b"], ["a", "b", "c", "d"]
    for g in range(200):
        x = style_game("tempo", 2, g, learner, everyone)
        assert x["learner_team"] in learner and x["bc_team"] in everyone
        assert x["learner_team"] != x["bc_team"]
        assert x == style_game("tempo", 2, g, learner, everyone)


def test_style_bonus_by_hand():
    from pokemon_rl.opponent_panel import style_bonus

    # Offense: one opposing KO (+1 team-fraction of HP) ignores own losses.
    assert style_bonus("offense", board(), board(own=2, foe=1, foe_ko=1), ("attack",) * 2) == 0.5
    # Preserve: half an own Pokemon's HP lost.
    assert style_bonus("preserve", board(), board(own=0.5, foe=3), ("attack",) * 2) == -0.125
    assert style_bonus("preserve", board(own=1, own_ko=1), board(own=1, own_ko=1), ()) == 0
    assert style_bonus("guard", board(), board(), ("attack", "protect")) == 0.1
    assert style_bonus("guard", board(), board(), ("protect", "protect")) == -0.1
    assert style_bonus("guard", board(), board(), ("attack", "attack")) == 0
    assert style_bonus("tempo", board(), board(), ("speed-set", "fakeout")) == pytest.approx(0.45)
    assert style_bonus("tempo", board(), board(), ("speed-hit", "attack")) == pytest.approx(0.1)
    assert style_bonus("tempo", board(), board(), ("attack", "protect")) == 0
