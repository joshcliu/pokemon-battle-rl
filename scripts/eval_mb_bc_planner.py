"""Paired actor swap for the frozen Regulation M-B three-turn planner on Sketch5."""

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import mb_opponent_search as battle
import mb_public_policy_search as adaptation
import mb_public_preview_search as preview
import run_mb_itemless_confirmation as itemless
import torch
from confirm_mb_opponent_search import LOCK, ROOT, SEEDS, SPEC, cells, freeze
from mb_policy import FineTune
from mb_residual_preview import pilot as trained_pilot
from vgc_posttrain import Match, atomic_rows, batch_obs, players

RUN = ROOT / "runs/sketch5-mb-bc-planner"
BASELINE = LOCK.parent / "games.csv.gz"
ARCHIVE_HASH = "a624469d7a98d679f6ed6168cdb95872a0e82bf511afb4bb6af6cd0086219fb7"
ARM = "bc-reply-deep"


@lru_cache(maxsize=1)
def released():
    return FineTune("native").eval().requires_grad_(False)


def bc_pilot(seed):
    assert seed in SEEDS
    return released()


def setup_worker():
    torch.set_num_threads(1)
    itemless.install()
    # These three modules import pilot by value. Replace all three in this
    # process and put both actor-dependent preview caches in a fresh namespace.
    preview.pilot = adaptation.pilot = battle.pilot = bc_pilot
    preview.RUN = adaptation.RUN = RUN
    RUN.mkdir(parents=True, exist_ok=True)


def check():
    freeze("reply-deep")
    addendum = json.loads(itemless.ADDENDUM.read_text())
    assert (
        hashlib.sha256(Path(itemless.__file__).read_bytes()).hexdigest()
        == addendum["adapter_sha256"]
    )
    assert hashlib.sha256(BASELINE.read_bytes()).hexdigest() == ARCHIVE_HASH
    setup_worker()
    match = Match()
    match.reset(SPEC["own_train"][0], SPEC["foe_train"][0], 71095519, "p1", preview="native")
    obs = batch_obs(match.obs())
    with torch.no_grad():
        actor = released()
        expected = players()[0].policy.get_logits(obs, actor_grad=False)[0]
        actual = actor.battle_logits(obs)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.allclose(actual, trained_pilot(2).battle_logits(obs)[0])
    assert all(module.pilot(2) is actor for module in (preview, adaptation, battle))
    print("Verified frozen controls, BC actor parity and separate preview caches.", flush=True)


@lru_cache(maxsize=1)
def reference():
    with gzip.open(BASELINE, "rt") as f:
        rows = {
            tuple(int(r[k]) for k in ("training_seed", "i", "j", "direction", "k")): r
            for r in csv.DictReader(f)
            if r["split"] == "primary" and r["method"] == "reply-deep"
        }
    assert len(rows) == 8192 and sum(r["reward"] == "1" for r in rows.values()) == 6969
    return rows


def batch(task):
    seed, cell = task
    i, j, direction, own, foe, start = cell
    dest = RUN / "scores" / f"s{seed}-{i}-{j}-{direction}.csv"
    if dest.exists():
        with dest.open() as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = battle.score((seed, cell, "reply-deep", 16))
        for row in rows:
            assert row["method"] == "reply-deep"
            row["method"] = ARM
    assert len(rows) == 16
    for k, r in enumerate(rows):
        archived = reference()[seed, i, j, direction, k]
        for key in (
            "training_seed",
            "i",
            "j",
            "direction",
            "k",
            "own",
            "foe",
            "sim",
            "side",
            "opp_lineup",
        ):
            assert str(r[key]) == archived[key], (dest, key)
        assert r["method"] == ARM and r["opponent"] == "released-bc"
        assert str(r["reward"]) in ("-1", "0", "1") and int(r["turns"]) > 0
        four = str(r["lineup"])
        assert len(four) == len(set(four)) == 4 and set(four) <= set("123456")
    if not dest.exists():
        atomic_rows(dest, rows)
    return dest.name


def run(jobs):
    tasks = [(s, c) for s in SEEDS for c in cells("primary")]
    random.Random(93047).shuffle(tasks)
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn"), initializer=setup_worker
    ) as pool:
        pending = [pool.submit(batch, task) for task in tasks]
        for count, done in enumerate(as_completed(pending), 1):
            name = done.result()
            if count == 1 or count % 8 == 0:
                print(
                    f"Verified {count}/{len(tasks)} batches ({count * 16} games), latest {name}",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    check()
    if not args.check_only:
        run(args.jobs)
