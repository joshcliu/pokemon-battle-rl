"""Paired closed-loop value-function ablation on the archived BC actor schedule."""

import argparse
import csv
import functools
import gzip
import hashlib
import json
import multiprocessing
import random
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mb_opponent_search as search
import numpy as np
import torch
from confirm_mb_opponent_search import ROOT, SEEDS, SPEC, cells
from eval_mb_bc_planner import check, released, setup_worker
from mb_ppo_critic import LeafEncoder, choices, neural_values
from mb_residual_preview import pilot
from report_mb_bc_planner import key
from vgc_posttrain import Match, atomic_rows, batch_obs

OUT = ROOT / "results/sketch5-mb-ppo-critic"
RUN = ROOT / "runs/sketch5-mb-ppo-critic/scores"
ARCHIVE = ROOT / "results/sketch5-mb-bc-planner/games.csv.gz"


@functools.lru_cache(maxsize=1)
def reference():
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == protocol["reference_sha256"]
    with gzip.open(ARCHIVE, "rt") as f:
        rows = {key(r): r for r in csv.DictReader(f)}
    assert len(rows) == 8192 and sum(r["bc_reward"] == "1" for r in rows.values()) == 7193
    return rows


def board_key(obs, view):
    raw = obs["observation"].tobytes() + obs["action_mask"].tobytes()
    raw += json.dumps(search.projection(view), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).digest()


def reset(match, own, foe, ref):
    sim = int(ref["sim"])
    match.reset(own, foe, sim, ref["side"], lineup=ref["bc_lineup"])
    assert (match.lineup, match.opponent.lineup) == (ref["bc_lineup"], ref["opp_lineup"])
    torch.manual_seed(sim + 700000000)


def game(seed, cell, g, prior, match):
    i, j, direction, own, foe, start = cell
    ref = reference()[seed, i, j, direction, g]
    assert (Path(own).stem, Path(foe).stem, start + g, ("p1", "p2")[g % 2]) == (
        ref["own"],
        ref["foe"],
        int(ref["sim"]),
        ref["side"],
    )
    reset(match, own, foe, ref)
    prefix = []
    first_difference = 0
    decisions = searched = different = shared_worlds = 0
    while True:
        raw = match.obs()
        small, neural, count = choices(batch_obs(raw), match.view, seed, prior)
        decisions += 1
        searched += count >= 2
        shared_worlds += count
        different += small != neural
        if not first_difference:
            prefix.append((board_key(raw, match.view), small))
            if small != neural:
                first_difference = decisions
        ended, result = match.step(neural)
        if ended:
            break
    neural_turns = match.battle.turn
    reset(match, own, foe, ref)
    steps = 0
    while True:
        raw = match.obs()
        if steps < len(prefix):
            digest, action = prefix[steps]
            assert board_key(raw, match.view) == digest
        else:
            action, _ = search.act(
                released(), batch_obs(raw), match.view, seed, prior, "reply-deep"
            )
        steps += 1
        ended, old_reward = match.step(action)
        if ended:
            break
    assert steps >= len(prefix)
    if not first_difference:
        assert (steps, old_reward, match.battle.turn) == (decisions, result, neural_turns)
    assert (old_reward, match.battle.turn) == (int(ref["bc_reward"]), int(ref["bc_turns"])), (
        seed,
        cell,
        g,
    )
    return dict(
        **{
            k: ref[k]
            for k in (
                "training_seed",
                "i",
                "j",
                "direction",
                "k",
                "own",
                "foe",
                "side",
                "sim",
                "opp_lineup",
            )
        },
        lineup=ref["bc_lineup"],
        small_reward=old_reward,
        critic_reward=result,
        small_turns=match.battle.turn,
        critic_turns=neural_turns,
        decisions=decisions,
        searched=searched,
        changed_actions=different,
        first_difference=first_difference,
        shared_prefix=len(prefix),
        matched_worlds=shared_worlds,
    )


def batch(task):
    seed, cell = task
    i, j, d, own, foe, _ = cell
    path = RUN / f"s{seed}-{i}-{j}-{d}.csv"
    if path.exists():
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert [key(r) for r in rows] == [(seed, i, j, d, k) for k in range(16)]
        return path.name
    prior = search.private_prior(own, search.public_fixture(own, foe), seed)
    match = Match()
    rows = []
    for k in range(16):
        try:
            rows.append(game(seed, cell, k, prior, match))
        except Exception:
            print(f"Failed seed {seed} cell {cell} replicate {k}", flush=True)
            traceback.print_exc()
            raise
    atomic_rows(path, rows)
    return path.name


def fixture():
    check()
    for seed, side in zip(SEEDS, ("p1", "p2", "p1", "p2"), strict=True):
        own, foe = SPEC["own_train"][seed], SPEC["foe_train"][seed]
        prior = search.private_prior(own, search.public_fixture(own, foe), seed)
        match = Match()
        match.reset(own, foe, 982015 + seed, side, preview="native")
        ob = match.obs()
        np.testing.assert_array_equal(LeafEncoder().encode(match.view), ob["observation"])
        with torch.no_grad():
            actual = neural_values(pilot(seed), [ob["observation"]])
            expected = (1 + pilot(seed).base.predict_values(batch_obs(ob)).item()) / 2
            np.testing.assert_allclose(actual, expected, atol=1e-6)
        _, _, n = choices(batch_obs(ob), match.view, seed, prior, audit=True)
        assert n >= 2
    reference()
    print(
        "Verified four PPO critics, native public leaf embeddings and frozen candidate/world/choice parity.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--fixture-only", action="store_true")
    args = p.parse_args()
    fixture()
    if not args.fixture_only:
        tasks = [(seed, c) for seed in SEEDS for c in cells("primary")]
        random.Random(721281).shuffle(tasks)
        with ProcessPoolExecutor(
            max_workers=args.jobs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=setup_worker,
        ) as pool:
            futures = [pool.submit(batch, t) for t in tasks]
            for i, f in enumerate(as_completed(futures), 1):
                name = f.result()
                if i == 1 or i % 8 == 0:
                    print(
                        f"Verified {i}/512 batches, {i * 16} paired results; latest {name}",
                        flush=True,
                    )
