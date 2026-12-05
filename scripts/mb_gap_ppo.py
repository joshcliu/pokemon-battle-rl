"""Forecast-gap weighting with frozen parent, outcome-only and equal-weight controls."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mb_disagreement_ppo as previous
import numpy as np
import torch
from mb_expert_feedback_ppo import actor, fit, setup
from mb_expert_iteration import leaf_value, plan, policy, public_info
from mb_joint_mechanics_ppo import joint, options
from mb_policy_iteration_eval import SEEDS
from mb_residual_preview import save
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

RUN = ROOT / "runs/sketch5-mb-gap-ppo"
OUT = ROOT / "results/sketch5-mb-gap-ppo"
TRAIN, PROBE = previous.TRAIN, previous.PROBE
ARMS = ("parent", "ppo", "equal", "weighted")


def roster_lock():
    file = OUT / "rosters.json"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "c2f54f530d965e661c01f23ae9d4524f9cc41c77bde3266610a538e68061eb58"
    )
    spec = json.loads(file.read_text())
    assert len(set(spec["sha256"])) == 16 and not set(spec["sha256"]) & set(spec["excluded"])
    for path, digest in spec["sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    return spec


def get_actor(seed, arm):
    if arm == "weighted":
        return actor(seed, "ppo-feedback", RUN)
    return actor(seed, "ppo-feedback" if arm == "equal" else arm, previous.RUN)


def weights_file(seed, game):
    return RUN / f"gaps-{seed}-{game}.json"


@torch.no_grad()
def replay(task):
    seed, game = task
    file = weights_file(seed, game)
    if file.exists():
        return
    d = torch.load(previous.game_path(seed, game), weights_only=False)
    model = policy(seed, 2)
    prior = public_info(d["own"], d["foe"], seed)[1]
    match = Match()
    match.reset(d["own"], d["foe"], d["sim"], d["side"], preview="native")
    gaps = []
    for i, (frame, dec, idx) in enumerate(
        zip(d["frames"], d["decisions"], d["actions"], strict=True)
    ):
        raw = match.obs()
        orig, pairs, _ = frame
        assert all(np.array_equal(raw[k], orig[k], equal_nan=True) for k in raw), (seed, game, i)
        turn, parent, teacher, worlds = dec
        assert turn == match.battle.turn
        if teacher is None or teacher == parent:
            gaps.append(None)
        else:
            f = plan(model, batch_obs(raw), match.view, seed, prior, leaf_value(seed, 2))
            assert f["worlds"] == worlds and torch.equal(f["pairs"], pairs)
            assert f["action"] == pairs[teacher].tolist()
            pi = f["ids"].index(parent)
            ti = f["ids"].index(teacher)
            vp, vt = float(f["values"][pi]), float(f["values"][ti])
            assert 0 <= vp <= 1 and 0 <= vt <= 1
            gaps.append(dict(parent=vp, teacher=vt, gap=max(0.0, vt - vp)))
        done, reward = match.step(pairs[idx].tolist())
        assert done == (i == len(d["frames"]) - 1)
    assert reward == d["reward"]
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(gaps) + "\n")
    tmp.replace(file)


def data_file(seed, game):
    return RUN / f"weighted-{seed}-{game}.pt"


def load_gaps(seed, game):
    return json.loads(weights_file(seed, game).read_text())


def fit_seed(seed):
    gaps = [load_gaps(seed, g) for g in range(TRAIN + PROBE)]
    train = np.array([r["gap"] for game in gaps[:TRAIN] for r in game if r is not None])
    mean = float(train.mean())
    assert mean > 0
    for game, rs in enumerate(gaps):
        d = torch.load(previous.game_path(seed, game), weights_only=False)
        for i, (r, label) in enumerate(zip(rs, d["labels"], strict=True)):
            assert (label is None) == (r is None)
            if r is not None:
                assert label[1].tolist() == [1.0]
                d["labels"][i] = (label[0], torch.tensor([r["gap"] / mean], dtype=torch.float32))
        save(data_file(seed, game), d)
    verify = RUN / "ones"
    verify.mkdir(exist_ok=True)
    fit(
        seed,
        game_path=previous.game_path,
        train=TRAIN,
        probe_games=PROBE,
        run=verify,
        out=verify,
        weight=1.0,
    )
    fit(seed, game_path=data_file, train=TRAIN, probe_games=PROBE, run=RUN, out=OUT, weight=1.0)
    for arm, folder in (("ppo-feedback", verify), ("ppo", RUN)):
        a = torch.load(folder / f"{arm}-{seed}.pt", weights_only=True)
        b = torch.load(previous.RUN / f"{arm}-{seed}.pt", weights_only=True)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), (seed, arm)
    (OUT / f"weights-{seed}.json").write_text(
        json.dumps(
            dict(
                n=len(train),
                mean=mean,
                quartiles=np.quantile(train, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                effective_n=float(train.sum() ** 2 / (train @ train)),
                all_ones_reproduces_equal=True,
                outcome_control_exact=True,
            ),
            indent=2,
        )
        + "\n"
    )
    probe(seed, float(np.quantile(train, 0.75)))


@torch.no_grad()
def probe(seed, q75):
    rows = []
    for game in range(TRAIN, TRAIN + PROBE):
        d = torch.load(previous.game_path(seed, game), weights_only=False)
        gaps = load_gaps(seed, game)
        picks = {
            a: joint(get_actor(seed, a), d["frames"], temperature=1.0)[0].probs.argmax(1).tolist()
            for a in ARMS
        }
        for i, (_, p, t, _) in enumerate(d["decisions"]):
            if t is None:
                continue
            assert picks["parent"][i] == p
            gap = 0 if p == t else gaps[i]["gap"]
            rows.append(
                dict(
                    seed=seed,
                    game=game,
                    step=i,
                    teacher=t,
                    disagreement=int(t != p),
                    gap=gap,
                    high=int(t != p and gap >= q75),
                    **{a: picks[a][i] for a in ARMS},
                )
            )
    atomic_rows(OUT / f"probe-{seed}.csv", rows)


def schedule(spec):
    for seed in SEEDS:
        for i, a in enumerate(spec["test_a"]):
            for j, b in enumerate(spec["test_b"]):
                for direction, (own, foe) in enumerate(((a, b), (b, a))):
                    start = (
                        1_024_000_000 + (seed - 2) * 100_000 + i * 1_000 + j * 20 + direction * 8
                    )
                    yield seed, (i, j, direction, own, foe, start)


@torch.no_grad()
def score(task):
    seed, cell, search = task
    i, j, d, own, foe, start = cell
    mode = "search" if search else "greedy"
    dest = RUN / f"eval-{mode}-{seed}-{i}-{j}-{d}.csv"
    if dest.exists():
        return
    prior = public_info(own, foe, seed)[1] if search else None
    match = Match()
    rows = []
    for k in range(2 if search else 4):
        side = ("p1", "p2")[k % 2]
        for arm in ARMS:
            model = get_actor(seed, arm)
            match.reset(own, foe, start + k, side, preview="native")
            while True:
                raw = match.obs()
                if search:
                    action = plan(
                        model, batch_obs(raw), match.view, seed, prior, leaf_value(seed, 2)
                    )["action"]
                else:
                    dist, _, pairs = joint(
                        model, [options(model.base, raw, match.view, seed)], temperature=1.0
                    )
                    action = pairs[0, int(dist.probs[0].argmax())].tolist()
                done, reward = match.step(action)
                if done:
                    break
            rows.append(
                dict(
                    seed=seed,
                    i=i,
                    j=j,
                    direction=d,
                    replicate=k,
                    side=side,
                    sim=start + k,
                    own=Path(own).stem,
                    foe=Path(foe).stem,
                    arm=arm,
                    deployment=mode,
                    lineup=match.lineup,
                    opp_lineup=match.opponent.lineup,
                    reward=reward,
                    turns=match.battle.turn,
                )
            )
        assert len({(r["lineup"], r["opp_lineup"]) for r in rows[-len(ARMS) :]}) == 1
    atomic_rows(dest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "fit", "standalone", "search"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    lock = roster_lock()
    RUN.mkdir(exist_ok=True, parents=True)
    if args.stage == "replay":
        fn, tasks = replay, [(s, g) for g in range(TRAIN + PROBE) for s in SEEDS]
    elif args.stage == "fit":
        fn, tasks = fit_seed, SEEDS
    else:
        fn, tasks = score, [(s, c, args.stage == "search") for s, c in schedule(lock)]
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=setup
    ) as pool:
        for i, _ in enumerate(pool.map(fn, tasks), 1):
            if i % 32 == 0 or i == len(tasks):
                print(args.stage, i, "/", len(tasks), flush=True)
