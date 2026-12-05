"""Score the locked 8×8 crossed-roster experiment with paired, roster-level intervals."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mb_disagreement_ppo import ARMS, OUT, PROBE, RUN, SEEDS, TRAIN, roster_lock, schedule


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def effects(delta, draws):
    by_team = delta.mean(axis=(2, 3, 4))
    boot = 100 * by_team[draws[0], draws[1]].mean(axis=(1, 2))

    def bounds(alpha):
        return [round(v, 3) for v in np.quantile(boot, [alpha / 2, 1 - alpha / 2])]

    return dict(
        delta_pp=round(100 * float(delta.mean()), 3),
        lower_upper_95=bounds(0.05),
        lower_upper_97_5=bounds(0.025),
        gained=int((delta == 1).sum()),
        lost=int((delta == -1).sum()),
        by_checkpoint_pp=(100 * delta.mean(axis=(0, 1, 3, 4))).round(3).tolist(),
    )


def score(mode, reps):
    lock = roster_lock()
    draw_rng = np.random.default_rng(20261203)
    draws = (draw_rng.integers(8, size=(20000, 8, 1)), draw_rng.integers(8, size=(20000, 1, 8)))
    wins = np.empty((8, 8, len(SEEDS), 2, reps, len(ARMS)), dtype=int)
    ties = Counter()
    sims = set()
    path = OUT / f"games-{mode}.csv.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt", newline="") as handle:
        writer = None
        for seed, cell in schedule(lock):
            i, j, d, own, foe, start = cell
            rows = read(RUN / f"eval-{mode}-{seed}-{i}-{j}-{d}.csv")
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            assert len(rows) == len(ARMS) * reps
            for k in range(reps):
                group = [r for r in rows if int(r["replicate"]) == k]
                assert len(group) == 3 and {r["arm"] for r in group} == set(ARMS)
                assert len({(r["lineup"], r["opp_lineup"]) for r in group}) == 1
                assert start + k not in sims
                sims.add(start + k)
                for row in group:
                    assert (row["deployment"], row["own"], row["foe"], row["side"]) == (
                        mode,
                        Path(own).stem,
                        Path(foe).stem,
                        ("p1", "p2")[k % 2],
                    )
                    assert tuple(int(row[x]) for x in ("i", "j", "direction", "seed", "sim")) == (
                        i,
                        j,
                        d,
                        seed,
                        start + k,
                    )
                    value = int(row["reward"])
                    assert value in (-1, 0, 1)
                    wins[i, j, SEEDS.index(seed), d, k, ARMS.index(row["arm"])] = int(value == 1)
                    ties[row["arm"]] += value == 0
    path.with_suffix(".tmp").replace(path)
    assert len(sims) == 8 * 8 * 4 * 2 * reps
    counts = dict(zip(ARMS, wins.sum(axis=(0, 1, 2, 3, 4)).tolist(), strict=True))
    diff = {other: effects(wins[..., 2] - wins[..., n], draws) for n, other in enumerate(ARMS[:2])}
    return dict(
        games_per_policy=len(sims),
        wins=counts,
        ties=ties,
        disagreement_minus=diff,
        beats_both_adjusted=all(e["lower_upper_97_5"][0] > 0 for e in diff.values()),
    )


def summarize_probe(stats):
    rows = [r for seed in SEEDS for r in read(OUT / f"probe-{seed}.csv")]
    assert len(rows) == stats["probe"]["searched"]
    assert sum(r["disagreement"] == "1" for r in rows) == stats["probe"]["disagreements"]
    counts = {}
    for arm in ARMS:
        g = [r for r in rows if r["disagreement"] == "1"]
        a = [r for r in rows if r["disagreement"] == "0"]
        counts[arm] = dict(
            corrected=sum(r[arm] == r["teacher"] for r in g),
            disagreements=len(g),
            kept=sum(r[arm] == r["teacher"] for r in a),
            agreements=len(a),
        )
    assert counts["parent"]["corrected"] == 0 and counts["parent"]["kept"] == len(a)
    fits = [r for seed in SEEDS for r in read(OUT / f"fit-{seed}.csv")]
    for arm in ARMS:
        rows = [r for r in fits if r["arm"] == arm]
        assert len(rows) == len(SEEDS)
        assert sum(int(r["train_games"]) for r in rows) == TRAIN * len(SEEDS)
        assert sum(int(r["probe_games"]) for r in rows) == PROBE * len(SEEDS)
        assert sum(int(r["train_labels"]) for r in rows) == stats["train"]["disagreements"]
    return counts


def main():
    data = json.loads((OUT / "collection.json").read_text())
    summary = dict(
        collection=data,
        probe=summarize_probe(data),
        standalone=score("greedy", 4),
        search=score("search", 2),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
