"""Verify matched game records and summarize the fixed planner-feedback experiment."""

import argparse
import csv
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/expert-feedback-ppo"
OUT = ROOT / "results/expert-feedback-ppo"
ARMS = ("parent", "ppo", "ppo-feedback")
SEEDS = (2, 3, 4, 5)


def read(file):
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


def roster_draws():
    rng = np.random.default_rng(20261202)
    team_a = rng.integers(4, size=(10000, 4, 1))
    team_b = rng.integers(8, size=(10000, 1, 8))
    return team_a, team_b


def paired_effect(delta, team_a, team_b):
    by_roster = delta.mean(axis=(2, 3, 4))
    bootstrap = 100 * by_roster[team_a, team_b].mean(axis=(1, 2))
    return dict(
        difference_pp=round(100 * delta.mean(), 3),
        bootstrap95_pp=np.quantile(bootstrap, [0.025, 0.975]).round(3).tolist(),
        gained=int((delta == 1).sum()),
        lost=int((delta == -1).sum()),
    )


def summarize(mode, repetitions):
    records = [r for f in sorted(RUN.glob(f"eval-{mode}-*.csv")) for r in read(f)]
    cells = {}
    for row in records:
        key = tuple(int(row[k]) for k in ("seed", "i", "j", "direction", "replicate"))
        arm = row["arm"]
        cell = cells.setdefault(key, {})
        assert row["deployment"] == mode and arm not in cell
        assert row["side"] == ("p1", "p2")[key[-1] % 2]
        cell[arm] = row
    assert set(cells) == set(product(SEEDS, range(4), range(8), range(2), range(repetitions)))
    wins = np.empty((4, 8, len(SEEDS), 2, repetitions, len(ARMS)), dtype=int)
    for (seed, i, j, d, k), group in cells.items():
        assert set(group) == set(ARMS)
        for field in ("own", "foe", "side", "lineup", "opp_lineup", "sim"):
            assert len({row[field] for row in group.values()}) == 1
        for a, arm in enumerate(ARMS):
            reward = int(group[arm]["reward"])
            assert reward in (-1, 0, 1)
            wins[i, j, SEEDS.index(seed), d, k, a] = reward == 1
    with gzip.open(OUT / f"games-{mode}.csv.gz", "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    counts = wins.sum(axis=(0, 1, 2, 3, 4))
    per_seed = wins.sum(axis=(0, 1, 3, 4))
    pairs = {}
    team_a, team_b = roster_draws()
    for a, b in ((2, 1), (2, 0), (1, 0)):
        delta = wins[..., a] - wins[..., b]
        pairs[f"{ARMS[a]} minus {ARMS[b]}"] = paired_effect(delta, team_a, team_b)
    return dict(
        games_per_arm=len(cells),
        wins=dict(zip(ARMS, counts.tolist(), strict=True)),
        wins_per_seed={
            s: dict(zip(ARMS, per_seed[n].tolist(), strict=True)) for n, s in enumerate(SEEDS)
        },
        ties={arm: sum(r["arm"] == arm and r["reward"] == "0" for r in records) for arm in ARMS},
        comparisons=pairs,
    )


def diagnostics():
    fits = [row for s in SEEDS for row in read(OUT / f"fit-{s}.csv")]
    assert len({(r["arm"], int(r["seed"])) for r in fits}) == len(fits) == len(ARMS) * len(SEEDS)
    for seed in SEEDS:
        for field in (
            "train_games",
            "train_decisions",
            "train_labels",
            "probe_games",
            "probe_labels",
        ):
            assert len({r[field] for r in fits if int(r["seed"]) == seed}) == 1
    base = [r for r in fits if r["arm"] == "parent"]
    summary = {
        field: sum(int(r[field]) for r in base)
        for field in (
            "train_games",
            "train_decisions",
            "train_labels",
            "probe_games",
            "probe_labels",
        )
    }
    for arm in ARMS:
        rows = [r for r in fits if r["arm"] == arm]
        weights = [int(r["probe_labels"]) for r in rows]
        summary[arm] = {
            k: float(np.average([float(r[k]) for r in rows], weights=weights))
            for k in ("probe_ce", "probe_agreement")
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strong", action="store_true", help="Summarize the 1.0 feedback weight.")
    if parser.parse_args().strong:
        RUN = ROOT / "runs/expert-feedback-ppo-strong"
        OUT = ROOT / "results/expert-feedback-ppo-strong"
    result = dict(
        greedy=summarize("greedy", 4), search=summarize("search", 2), diagnostics=diagnostics()
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
