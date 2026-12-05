"""Score win-chance shaping arms on the reward factorial's schedule and compare paired arms.

Default: the 4,096-decision arm. --long: the Engaging reproduction check and the long arms.
"""

import argparse
import csv
import gzip
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from eval_mb_rewards import schedule, terminal_fields
from mb_policy import load_trained
from mb_reward_factorial import verify_assets
from mb_winprob_shaping import OUT, RUN, SPEC
from report_mb_posttraining import interval
from vgc_posttrain import ROOT, atomic_rows, eval_job

FACTORIAL = ROOT / "results/sketch5-mb-reward-factorial"
CELLS = {"familiar": "own_train_foe_train", "forward": "own_test_foe_test", "reverse": "reciprocal"}
SEEDS = SPEC["training_seeds"]
LABELS = [f"ppo-winprob-{s}" for s in SEEDS]
LONG = SPEC["long"]
CHECK = [f"check/none-{s}" for s in SEEDS]


def long_label(reward, seed, steps):
    return f"long/{reward}-{seed}/policy-{steps}"


LONG_LABELS = [
    long_label(r, s, c) for c in LONG["checkpoints"] for r in LONG["rewards"] for s in SEEDS
]


def policy_path(label):
    return RUN / label / "policy.pt" if "/policy-" not in label else RUN / f"{label}.pt"


def score_path(label):
    return RUN / "scores" / f"{label.replace('/', '__')}.csv"


@lru_cache(maxsize=2)
def model_for(label):
    return load_trained(policy_path(label))


def score(task):
    return eval_job(task, actor_loader=model_for, terminal_metrics=terminal_fields)


def evaluate(jobs, labels):
    """Score every listed checkpoint that has no score file yet, all games in one pool."""
    (RUN / "scores").mkdir(parents=True, exist_ok=True)
    pending = [x for x in labels if not score_path(x).exists()]
    missing = [x for x in pending if not policy_path(x).exists()]
    if missing:
        raise FileNotFoundError(f"Untrained checkpoints: {missing}")
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {x: [pool.submit(score, t) for t in schedule(x)] for x in pending}
        for label, parts in futures.items():
            rows = [r for f in parts for r in f.result()]
            assert len(rows) == sum(len(t[4]) for t in schedule(label))
            atomic_rows(score_path(label), rows)
            print(label, len(rows), sum(r["reward"] == 1 for r in rows), flush=True)


def read_arm(labels):
    by_seed = {}
    for s, label in zip(SEEDS, labels, strict=True):
        with score_path(label).open() as handle:
            by_seed[s] = list(csv.DictReader(handle))
    return wins_array(by_seed)


def wins_array(rows_by_seed):
    """Stack per-seed wins as (seed, own roster, foe roster, game), ordered by battle seed."""
    out = {}
    for name, raw in CELLS.items():
        per_seed = []
        for s in SPEC["training_seeds"]:
            rs = sorted(
                (r for r in rows_by_seed[s] if r["cell"] == raw), key=lambda r: int(r["seed"])
            )
            assert len(rs) == 256, (s, name, len(rs))
            per_seed.append(
                np.asarray([r["reward"] == "1" for r in rs], dtype=float).reshape(4, 8, 8)
            )
        out[name] = np.stack(per_seed)
    out["held-out (primary)"] = (out["forward"] + out["reverse"]) / 2
    return out, rows_by_seed


def factorial_arm(mode):
    by_seed = defaultdict(list)
    with gzip.open(FACTORIAL / "games.csv.gz", "rt") as handle:
        for r in csv.DictReader(handle):
            if r["algorithm"] == "ppo" and r["mode_name"] == mode:
                by_seed[int(r["training_seed"])].append(r)
    return wins_array(by_seed)


def contrast(effects, name, d, **extra):
    for cell, v in d.items():
        lo, hi = interval(v)
        effects.append(
            dict(
                **extra,
                effect=name,
                cell=cell,
                delta_pp=100 * v.mean(),
                lo95=lo,
                hi95=hi,
                seeds_positive=int((v.mean(axis=(1, 2, 3)) > 0).sum()),
            )
        )


def compare_long():
    key = lambda r: (r["cell"], r["seed"], r["side"], r["own"], r["foe"])  # noqa: E731
    # Reproduction check: Engaging retraining against the factorial's Sketch5 games.
    _, check_rows = read_arm(CHECK)
    _, old_rows = factorial_arm("none")
    repro = []
    for s in SEEDS:
        old = {key(r): r["reward"] for r in old_rows[s]}
        new = {key(r): r["reward"] for r in check_rows[s]}
        assert old.keys() == new.keys()
        same = sum(old[k] == new[k] for k in old)
        repro.append(dict(seed=s, games=len(old), identical_outcomes=same))
    atomic_rows(OUT / "long-reproduction-check.csv", repro)
    print("reproduction check", repro, flush=True)
    scores, effects = [], []
    for steps in LONG["checkpoints"]:
        arms = {r: read_arm([long_label(r, s, steps) for s in SEEDS])[0] for r in LONG["rewards"]}
        for arm, cells in arms.items():
            for cell, v in cells.items():
                lo, hi = interval(v)
                scores.append(
                    dict(steps=steps, arm=arm, cell=cell, win_pct=100 * v.mean(), lo95=lo, hi95=hi)
                )
        for a, b in (("winprob", "none"), ("alive", "none"), ("winprob", "alive")):
            d = {c: arms[a][c] - arms[b][c] for c in arms[a]}
            contrast(effects, f"{a} minus {b}", d, steps=steps)
    atomic_rows(OUT / "long-scores.csv", scores)
    atomic_rows(OUT / "long-effects.csv", effects)
    for e in effects:
        if e["cell"] == "held-out (primary)":
            print(e, flush=True)


def compare():
    new, new_rows = read_arm(LABELS)
    arms = {"winprob": new} | {m: factorial_arm(m)[0] for m in ("none", "hp", "alive")}
    # Same battle seeds, sides and rosters as the factorial arm, game for game.
    _, old_rows = factorial_arm("none")
    for s in SPEC["training_seeds"]:
        key = lambda r: (r["cell"], r["seed"], r["side"], r["own"], r["foe"])  # noqa: E731
        assert sorted(map(key, new_rows[s])) == sorted(map(key, old_rows[s]))
    scores, effects = [], []
    for arm, cells in arms.items():
        for cell, v in cells.items():
            lo, hi = interval(v)
            scores.append(dict(arm=arm, cell=cell, win_pct=100 * v.mean(), lo95=lo, hi95=hi))
    for other in ("none", "hp", "alive"):
        for cell in arms["winprob"]:
            d = arms["winprob"][cell] - arms[other][cell]
            lo, hi = interval(d)
            effects.append(
                dict(
                    effect=f"winprob minus {other}",
                    cell=cell,
                    delta_pp=100 * d.mean(),
                    lo95=lo,
                    hi95=hi,
                    seeds_positive=int((d.mean(axis=(1, 2, 3)) > 0).sum()),
                )
            )
    atomic_rows(OUT / "scores.csv", scores)
    atomic_rows(OUT / "effects.csv", effects)
    for e in effects:
        if e["cell"] == "held-out (primary)":
            print(e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--long", action="store_true", help="Use the check and long-budget arms")
    args = ap.parse_args()
    verify_assets()
    if args.compare:
        compare_long() if args.long else compare()
    else:
        evaluate(args.jobs, CHECK + LONG_LABELS if args.long else LABELS)
