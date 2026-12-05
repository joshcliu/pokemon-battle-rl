"""Evaluate forecasted move advantages with paired continuations from held-out positions."""

import argparse
import csv
import gzip
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from mb_gap_ppo import OUT, PROBE, RUN, SEEDS, TRAIN, get_actor, load_gaps, previous, setup
from mb_joint_mechanics_ppo import joint, options
from vgc_posttrain import Match


@torch.no_grad()
def check(task):
    seed, g = task
    path = RUN / f"branch-{seed}-{g}.json"
    if path.exists():
        return
    data = torch.load(previous.game_path(seed, g), weights_only=False)
    model = get_actor(seed, "parent")
    match = Match()
    rows = []
    for i, rec in enumerate(load_gaps(seed, g)):
        if rec is None:
            continue
        _, p, t, _ = data["decisions"][i]
        scores = []
        for which in (p, t):
            match.reset(data["own"], data["foe"], data["sim"], data["side"], preview="native")
            for frame, k in zip(data["frames"][:i], data["actions"][:i], strict=True):
                assert not match.step(frame[1][k].tolist())[0]
            raw = match.obs()
            assert all(np.array_equal(raw[k], data["frames"][i][0][k], equal_nan=True) for k in raw)
            done, reward = match.step(data["frames"][i][1][which].tolist())
            while not done:
                frame = options(model.base, match.obs(), match.view, seed)
                dist, _, pairs = joint(model, [frame], temperature=1.0)
                done, reward = match.step(pairs[0, int(dist.probs[0].argmax())].tolist())
            scores.append((reward + 1) / 2)
        rows.append(
            dict(seed=seed, game=g, step=i, pred=rec["gap"], parent=scores[0], teacher=scores[1])
        )
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(rows) + "\n")
    temp.replace(path)


def report():
    rows = []
    # Numerator and denominator by complete probe battle, including games with no qualifying positions.
    counts = np.zeros((4, PROBE, 2, 3))
    for n, seed in enumerate(SEEDS):
        threshold = json.loads((OUT / f"weights-{seed}.json").read_text())["quartiles"][3]
        for j in range(PROBE):
            g = TRAIN + j
            for row in json.loads((RUN / f"branch-{seed}-{g}.json").read_text()):
                high = int(row["pred"] >= threshold)
                counts[n, j, high] += [1, row["pred"], row["teacher"] - row["parent"]]
                rows.append(dict(**row, high=high))
    assert len(rows) == 479
    from report_mb_gap_ppo import read

    expected = {
        (int(r["seed"]), int(r["game"]), int(r["step"])): int(r["high"])
        for seed in SEEDS
        for r in read(OUT / f"probe-{seed}.csv")
        if int(r["disagreement"])
    }
    assert {(r["seed"], r["game"], r["step"]): r["high"] for r in rows} == expected
    rng = np.random.default_rng(1864274)
    sampled = rng.integers(PROBE, size=(20000, 4, PROBE))
    d = counts[np.arange(4)[None, :, None], sampled].sum(axis=(1, 2))
    boot = 100 * d[..., 2] / d[..., 0]
    sums = counts.sum(axis=(0, 1))
    observed = 100 * sums[:, 2] / sums[:, 0]
    summary = {}
    for h, name in enumerate(("other", "upper_quartile")):
        summary[name] = dict(
            n=int(sums[h, 0]),
            forecast_gap_pp=100 * sums[h, 1] / sums[h, 0],
            realized_pp=observed[h],
            ci95=np.percentile(boot[:, h], [2.5, 97.5]).tolist(),
        )
    summary["high_minus_other"] = dict(
        realized_pp=observed[1] - observed[0],
        ci95=np.percentile(boot[:, 1] - boot[:, 0], [2.5, 97.5]).tolist(),
    )
    with gzip.open(OUT / "branches.csv.gz", "wt", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (OUT / "branches.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["check", "report"])
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    if args.stage == "report":
        report()
    else:
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=setup
        ) as pool:
            for i, _ in enumerate(
                pool.map(check, [(s, g) for g in range(TRAIN, TRAIN + PROBE) for s in SEEDS]), 1
            ):
                if i % 16 == 0:
                    print(i, flush=True)
