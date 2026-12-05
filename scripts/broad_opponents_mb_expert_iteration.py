"""Measure the frozen expert-iteration planner against VGC-Bench's heuristic bots.

The third prospective test only used two opponents: the released BC player and an
independent PPO. This adds the three heuristic bots shipped with VGC-Bench (random,
max base power, simple heuristics) on the same 16 reserved rosters. It is a
measurement only: nothing is selected from it, and it never writes to the frozen
`confirmation/` folder. Every opponent keeps the BC player's team preview, as the
PPO transfer test did, so only the battle pilot changes.

Stages:
  score    play every (seed, cell, opponent) shard; finished shards are skipped
  report   win rates per opponent with crossed-bootstrap intervals (seed x team A x team B x game)
"""

import argparse
import copy
import csv
import gzip
import io
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import confirm_mb_expert_iteration as confirm
import mb_expert_iteration as ei
import numpy as np
from mb_policy_iteration_eval import SEEDS
from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer, baselines
from report_mb_policy_iteration import interval
from vgc_posttrain import atomic_rows

from pokemon_rl import move_log

OUT = ei.OUT / "broad-opponents"
RUN = ei.RUN / "broad-opponents"
BOTS = {
    "random": RandomPlayer,
    "max-base-power": MaxBasePowerPlayer,
    "simple-heuristics": SimpleHeuristicsPlayer,
}
# poke-env 0.16.1 baselines.py, byte-identical to the VGC-Bench fork (as in evaluate_vgcbench.py)
BASELINE_HASH = "8e5812fa9bbb879aaeec32c706f3eee9bd8bf7de0ae102eff0be3d1c0f6a8e85"
BASE = 993_000_000  # unused by every earlier test (990M-992M are the confirmation's)
GAMES = 4  # per direction per cell per seed: 8 x 8 x 2 x 4 x 4 seeds = 2,048 games per bot


@lru_cache(maxsize=3)
def bot(name):
    from vgc_posttrain import FORMAT

    return BOTS[name](battle_format=FORMAT, start_listening=False)


def installer(name):
    """Return a replacement for `ei.transfer_rival` that makes the opponent a heuristic bot."""

    def install(match):
        other = bot(name)
        reset = match.reset

        def seeded_reset(own, foe, seed, side, **kw):
            random.seed(seed + 800_000_000)  # the heuristics draw from Python's and NumPy's RNGs
            np.random.seed((seed + 800_000_000) % 2**32)
            return reset(own, foe, seed, side, **kw)

        def order(view):
            o = other.choose_move(view)
            match.defaults = getattr(match, "defaults", 0) + int(o.message == "/choose default")
            return o.message.removeprefix("/choose ")

        match.reset = seeded_reset
        match.opponent = copy.copy(match.opponent)
        match.opponent.order = order

    return install


def cells(s):
    for i, j, d, own, foe, _ in confirm.cells("primary", s):
        yield i, j, d, own, foe, BASE + 10000 * i + 100 * j + 20 * d


def shard(name, seed, i, j, d):
    return RUN / name / f"s{seed}-{i}-{j}-{d}.csv"


def task(job):
    name, seed, rnd, cell, games = job
    i, j, d = cell[:3]
    dest = shard(name, seed, i, j, d)
    if dest.exists():
        return
    ei.transfer_rival = installer(name)
    with move_log.capture(ei) as logs:
        rows = ei.play_games(seed, rnd, "planner", cell, games, transfer=True)
    for r in rows:
        r["opponent"] = name
    move_log.save(move_log.sidecar(dest), rows, logs)
    atomic_rows(dest, rows)


def score(jobs, names, games, seeds, limit=None):
    lock = confirm.frozen()
    assert confirm.digest(baselines.__file__) == BASELINE_HASH, "heuristic bots changed"
    s = confirm.spec()
    rnd = lock["round"]
    todo = [
        (n, seed, rnd, c, games)
        for n in names
        for seed in seeds
        for c in list(cells(s))[:limit]
        if not shard(n, seed, *c[:3]).exists()
    ]
    print(f"{lock['method']}: {len(todo)} shards to play", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        for k, _ in enumerate(pool.map(task, todo, chunksize=1), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} shards", flush=True)


def report(names, games):
    assert confirm.digest(baselines.__file__) == BASELINE_HASH, "heuristic bots changed"
    s = confirm.spec()
    a, b = s["confirmation_a"], s["confirmation_b"]
    out, rows = [], []
    for n in names:
        x = np.full((len(SEEDS), len(a), len(b), 2, games), np.nan)
        for si, seed in enumerate(SEEDS):
            for i, j, d, *_ in cells(s):
                with shard(n, seed, i, j, d).open() as h:
                    part = list(csv.DictReader(h))
                assert len(part) == games, f"{n} s{seed}-{i}-{j}-{d}: {len(part)} games"
                for k, r in enumerate(part):
                    x[si, i, j, d, k] = r["reward"] == "1"
                    rows.append(r)
        assert np.isfinite(x).all()
        lo, hi = interval(x.mean(3))
        out.append(
            dict(
                opponent=n, wins=int(x.sum()), games=x.size, win_pct=100 * x.mean(), low=lo, high=hi
            )
        )
        print(f"{n}: {int(x.sum())}/{x.size} = {100 * x.mean():.2f}% ({lo} to {hi})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_rows(OUT / "results.csv", out)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (OUT / "games.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "report"))
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--bots", nargs="+", default=list(BOTS))
    p.add_argument("--games", type=int, default=GAMES)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--limit", type=int, help="smoke test: only the first N cells")
    a = p.parse_args()
    if a.stage == "score":
        score(a.jobs, a.bots, a.games, a.seeds, a.limit)
    else:
        report(a.bots, a.games)


if __name__ == "__main__":
    main()
