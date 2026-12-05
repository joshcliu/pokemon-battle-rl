import numpy as np

from pokemon_rl.regret import entropy, solve


def test_rock_paper_scissors_is_uniform():
    rps = np.array([[0.5, 0.0, 1.0], [1.0, 0.5, 0.0], [0.0, 1.0, 0.5]])
    x, y, value, gap = solve(rps)
    assert np.allclose(x, 1 / 3, atol=0.02) and np.allclose(y, 1 / 3, atol=0.02)
    assert abs(value - 0.5) < 0.01 and gap < 0.02


def test_matching_pennies_is_uniform():
    x, y, value, gap = solve(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(x, 0.5, atol=0.02) and np.allclose(y, 0.5, atol=0.02)
    assert gap < 0.02


def test_dominated_row_gets_no_weight():
    # Row 2 is worse than row 0 against every column.
    a = np.array([[0.6, 0.4, 0.7], [0.3, 0.8, 0.5], [0.5, 0.3, 0.6]])
    x, _, _, gap = solve(a, iterations=4000)
    assert x[2] < 0.01 and gap < 0.01


def test_saddle_point_is_pure():
    a = np.array([[0.4, 0.5], [0.6, 0.7]])  # row 1 dominates; column 0 then minimizes
    x, y, value, _ = solve(a)
    assert x[1] > 0.99 and y[0] > 0.99 and abs(value - 0.6) < 1e-3


def test_entropy():
    assert entropy([1.0, 0.0]) == 0.0
    assert abs(entropy([0.5, 0.5]) - np.log(2)) < 1e-12


def test_rectangular_tables():
    # 3 rows x 2 columns: row 2 is a hedge that beats the mix of the other two.
    a = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.6]])
    x, y, value, gap = solve(a, iterations=4000)
    assert x[2] > 0.99 and abs(value - 0.6) < 0.01 and gap < 0.01
    # 2 rows x 4 columns, matching pennies with duplicated columns.
    b = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    x, y, value, gap = solve(b)
    assert np.allclose(x, 0.5, atol=0.02) and abs(value - 0.5) < 0.02 and gap < 0.02
    x, y, value, gap = solve(np.random.default_rng(0).random((6, 8)))
    assert len(x) == 6 and len(y) == 8 and gap < 0.02
