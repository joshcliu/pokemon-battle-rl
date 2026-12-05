"""Play frozen policies directly on identical fixtures, once with each roster."""

import argparse
import copy
import csv
import gzip
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from mb_gap_ppo import OUT, RUN, SEEDS, get_actor, joint, options, roster_lock, setup
from poke_env.environment import DoublesEnv
from report_mb_disagreement_ppo import read
from vgc_posttrain import Match, atomic_rows

CONTROLS = ("parent", "ppo", "equal")
FINETUNED = "weighted"


@torch.no_grad()
def play(task):
    seed, i, j, team_a, team_b = task
    dest = RUN / f"direct-{seed}-{i}-{j}.csv"
    if dest.exists():
        return
    match = Match()
    match.opponent = copy.copy(match.opponent)

    def move(model, view, raw):
        dist, _, pairs = joint(model, [options(model.base, raw, view, seed)], temperature=1.0)
        return pairs[0, int(dist.probs[0].argmax())].numpy()

    def opposite(view):
        raw = dict(
            observation=match.player.embed_battle(view, fake_rating=2000),
            action_mask=np.asarray(DoublesEnv.get_action_mask(view), dtype=np.int8),
        )
        return DoublesEnv.action_to_order(
            move(bmodel, view, raw), view, strict=True
        ).message.removeprefix("/choose ")

    match.opponent.order = opposite
    rows = []
    for rep in range(2):
        sim = 1_026_000_000 + (seed - 2) * 100_000 + i * 1_000 + j * 20 + rep
        side = ("p1", "p2")[rep]
        for control in CONTROLS:
            for team in ("a", "b"):
                amodel = get_actor(seed, FINETUNED if team == "a" else control)
                bmodel = get_actor(seed, control if team == "a" else FINETUNED)
                match.reset(team_a, team_b, sim, side, preview="native")
                while True:
                    done, reward = match.step(move(amodel, match.view, match.obs()).tolist())
                    if done:
                        break
                rows.append(
                    dict(
                        seed=seed,
                        i=i,
                        j=j,
                        rep=rep,
                        sim=sim,
                        side_a=side,
                        roster_a=Path(team_a).stem,
                        roster_b=Path(team_b).stem,
                        lineup_a=match.lineup,
                        lineup_b=match.opponent.lineup,
                        candidate_team=team,
                        control=control,
                        candidate_reward=reward if team == "a" else -reward,
                        turns=match.battle.turn,
                    )
                )
        assert len({(r["lineup_a"], r["lineup_b"]) for r in rows[-2 * len(CONTROLS) :]}) == 1
    atomic_rows(dest, rows)


def schedule():
    lock = roster_lock()
    for seed, i, j in product(SEEDS, range(8), range(8)):
        yield seed, i, j, lock["test_a"][i], lock["test_b"][j]


def report():
    scores = np.full((len(CONTROLS), 8, 8, 4, 2, 2), np.nan)
    keys = set()
    path = OUT / "games-direct.csv.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt", newline="") as f:
        writer = None
        for seed, i, j, a, b in schedule():
            rows = read(RUN / f"direct-{seed}-{i}-{j}.csv")
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            assert len(rows) == 4 * len(CONTROLS)
            for rep in range(2):
                group = [r for r in rows if int(r["rep"]) == rep]
                assert len({(r["lineup_a"], r["lineup_b"]) for r in group}) == 1
                assert {(r["control"], r["candidate_team"]) for r in group} == set(
                    product(CONTROLS, ("a", "b"))
                )
                sim = 1_026_000_000 + (seed - 2) * 100_000 + i * 1_000 + j * 20 + rep
                assert sim not in keys
                keys.add(sim)
                for r in group:
                    assert [int(r[x]) for x in ("seed", "i", "j", "sim")] == [seed, i, j, sim]
                    assert (r["roster_a"], r["roster_b"], r["side_a"]) == (
                        Path(a).stem,
                        Path(b).stem,
                        ("p1", "p2")[rep],
                    )
                    val = int(r["candidate_reward"])
                    assert val in (-1, 0, 1)
                    scores[
                        CONTROLS.index(r["control"]),
                        i,
                        j,
                        seed - 2,
                        rep,
                        ("a", "b").index(r["candidate_team"]),
                    ] = val
    path.with_suffix(".tmp").replace(path)
    assert np.isfinite(scores).all()
    rng = np.random.default_rng(20261203)
    ia = rng.integers(8, size=(20000, 8, 1))
    ib = rng.integers(8, size=(20000, 1, 8))
    summary = {}
    for control, r in zip(CONTROLS, scores, strict=True):
        cells = ((1 + r) / 2).mean(axis=(2, 3, 4))
        draw = 100 * cells[ia, ib].mean(axis=(1, 2))
        summary[control] = dict(
            wins=int((r == 1).sum()),
            losses=int((r == -1).sum()),
            ties=int((r == 0).sum()),
            score_pct=round(100 * cells.mean(), 3),
            interval95_pct=np.percentile(draw, [2.5, 97.5]).round(3).tolist(),
            interval_adjusted_pct=np.percentile(
                draw, [2.5 / len(CONTROLS), 100 - 2.5 / len(CONTROLS)]
            )
            .round(3)
            .tolist(),
            sweeps=int((r.mean(-1) == 1).sum()),
            swept=int((r.mean(-1) == -1).sum()),
        )
    (OUT / "direct.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("play", "report"))
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    if args.stage == "report":
        report()
    else:
        tasks = list(schedule())
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=setup
        ) as pool:
            for i, _ in enumerate(pool.map(play, tasks), 1):
                if i % 32 == 0:
                    print(i, "/", len(tasks), flush=True)
