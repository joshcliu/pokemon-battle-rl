"""Verify self-play lineages, game pairings, and paired win-rate intervals."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from report_mb_policy_iteration import interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sketch5-mb-iterative-selfplay"
RUN = ROOT / "runs/sketch5-mb-iterative-selfplay"
SPEC = json.loads((ROOT / "results/sketch5-mb-policy-iteration/protocol.json").read_text())
PARENT = ROOT / "results/sketch5-mb-actor-guided-search/games.csv.gz"
SEEDS = SPEC["training_seeds"]
ARMS = ("fixed", "rolling")
DEPLOY = {"actor": "alone_reward", "search": "reward"}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return SEEDS.index(int(r["training_seed"])), *(int(r[k]) for k in ("i", "j", "direction", "k"))


def sources():
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            previous = None
            for gen in range(1, 5):
                tag = f"{'common' if gen == 1 else arm}-{seed}-g{gen}"
                folder = OUT / "training"
                (line,) = read(folder / f"{tag}-lineage.csv")
                if gen == 1:
                    parent = line["start_hash"]
                else:
                    assert line["start_hash"] == previous
                assert line["opponent_hash"] == (parent if arm == "fixed" else line["start_hash"])
                previous = line["model_hash"]
                logs = read(folder / f"{tag}-updates.csv")
                assert len(logs) == 16 and int(logs[-1]["steps"]) == 4096
                episodes = read(folder / f"{tag}-games.csv")
                played = [r for r in episodes if r["reward"]]
                assert len(episodes) - len(played) == 4
                assert sum(int(r["finished"]) for r in logs) == len(played)
                rows.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        generation=gen,
                        steps=4096,
                        games=len(played),
                        wins=sum(r["reward"] == "1" for r in played),
                        draws=sum(r["reward"] == "0" for r in played),
                        opponent_hash=line["opponent_hash"],
                        model_hash=previous,
                    )
                )
    write(OUT / "training.csv", rows)


def describe(name, x, count, draws=""):
    lo, hi = interval(x.mean(axis=3))
    return dict(
        comparison=name,
        games=count,
        percent=round(100 * x.mean(), 3),
        low95=lo,
        high95=hi,
        draws=draws,
        seed_percent=" / ".join(f"{100 * y.mean():.2f}" for y in x),
    )


def report():
    sources()
    shape = (4, 4, 8, 2, 8)
    parent = {key(r): r for r in read(PARENT) if r["arm"] == "distilled"}
    assert len(parent) == np.prod(shape)
    games = [r for p in sorted((RUN / "scores").glob("*.csv")) for r in read(p)]
    assert len(games) == 2 * len(parent)
    write(OUT / "games.csv.gz", games)
    fields = ("own", "foe", "lineup", "opp_lineup", "sim", "side", "training_seed")
    values, summary, per_team = {}, [], []
    for arm in ("parent", *ARMS):
        rows = list(parent.values()) if arm == "parent" else [r for r in games if r["arm"] == arm]
        assert len(rows) == len({key(r) for r in rows}) == len(parent)
        for deploy, field in DEPLOY.items():
            x = np.full(shape, np.nan)
            for r in rows:
                idx = key(r)
                ref = parent[idx]
                assert all(r[k] == ref[k] for k in fields)
                outcome = int(r[field])
                assert outcome in (-1, 0, 1)
                x[idx] = float(outcome == 1)
            assert np.isfinite(x).all()
            values[arm, deploy] = x
            summary.append(
                describe(f"{arm} {deploy}", x, x.size, sum(r[field] == "0" for r in rows))
            )
            for team in sorted({r["own"] for r in rows}):
                outcomes = [int(r[field]) for r in rows if r["own"] == team]
                per_team.append(
                    dict(
                        arm=arm,
                        deployment=deploy,
                        team=team,
                        games=len(outcomes),
                        wins=outcomes.count(1),
                        draws=outcomes.count(0),
                    )
                )
    for deploy in DEPLOY:
        for a, b in (("rolling", "fixed"), ("rolling", "parent"), ("fixed", "parent")):
            delta = values[a, deploy] - values[b, deploy]
            summary.append(describe(f"{a} minus {b} {deploy}", delta, delta.size))
    h2h = [r for p in sorted((RUN / "versus").glob("*.csv")) for r in read(p)]
    head = np.full((*shape[:4], 2, 2), np.nan)
    assert len(h2h) == head.size
    for r in h2h:
        idx = key(r)
        assert all(r[k] == parent[idx][k] for k in fields)
        ix = (*idx, ARMS.index(r["arm"]))
        assert np.isnan(head[ix])
        head[ix] = float(int(r["rolling_reward"]) == 1)
    assert np.isfinite(head).all()
    summary.append(
        describe(
            "rolling wins head-to-head",
            head.mean(axis=-1),
            head.size,
            sum(r["rolling_reward"] == "0" for r in h2h),
        )
    )
    write(OUT / "head-to-head.csv.gz", h2h)
    write(OUT / "summary.csv", summary)
    write(OUT / "per-team.csv", per_team)
    print((OUT / "summary.csv").read_text(), end="")


if __name__ == "__main__":
    report()
