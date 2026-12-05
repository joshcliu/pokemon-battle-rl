"""Compare the two feedback weights on exactly matched evaluation battles."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from report_expert_feedback_ppo import paired_effect, roster_draws

ROOT = Path(__file__).resolve().parents[1] / "results"
PRIMARY = ROOT / "expert-feedback-ppo"
STRONG = ROOT / "expert-feedback-ppo-strong"


def games(path):
    with gzip.open(path, "rt", newline="") as file:
        records = list(csv.DictReader(file))
    keyed = {
        (r["arm"], *(int(r[k]) for k in ("i", "j", "seed", "direction", "replicate"))): r
        for r in records
    }
    assert len(records) == len(keyed)
    return keyed


def contrast(deployment, repetitions):
    name = f"games-{deployment}.csv.gz"
    weak = games(PRIMARY / name)
    strong = games(STRONG / name)
    assert weak.keys() == strong.keys()
    diff = np.full((4, 8, 4, 2, repetitions), np.nan)
    for key, a in weak.items():
        b = strong[key]
        arm, i, j, seed, direction, replicate = key
        if arm in ("parent", "ppo"):
            assert a == b, key
            continue
        assert {k: v for k, v in a.items() if k not in ("reward", "turns")} == {
            k: v for k, v in b.items() if k not in ("reward", "turns")
        }, key
        diff[i, j, seed - 2, direction, replicate] = int(b["reward"] == "1") - int(
            a["reward"] == "1"
        )
    assert np.isfinite(diff).all()
    return paired_effect(diff, *roster_draws())


if __name__ == "__main__":
    result = {mode: contrast(mode, reps) for mode, reps in (("greedy", 4), ("search", 2))}
    path = PRIMARY / "weight-comparison.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path.read_text())
