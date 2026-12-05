"""Opponent #3: the released BC battle pilot with other team previews vs the frozen planner.

Every opponent so far chose its four Pokemon and its leads with BC's learned preview.
This keeps BC's battle play and swaps only its preview:
  bc-native  BC's own learned preview (matched control on the same games)
  random     four random slots out of six, first two lead (fixed by the simulator seed)
  listed     the first four in published team order, first two lead
The frozen expert-iteration round-2 planner plays the 16 reserved rosters, 4 games per
direction per cell per pilot seed (2,048 games per arm), on simulation base 994M.
Measurement only: nothing is selected from these games, no method is tuned on them,
and the frozen `confirmation/` folder is never written.

Stages:
  score    play every (arm, seed, cell) shard; finished shards are skipped (resumable)
  report   win rate per arm and paired change vs bc-native (crossed-bootstrap intervals)
"""

import argparse
import copy
import csv
import gzip
import io
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import confirm_mb_expert_iteration as confirm
import mb_expert_iteration as ei
import numpy as np
from mb_policy_iteration_eval import SEEDS
from report_mb_policy_iteration import interval
from vgc_posttrain import atomic_rows

from pokemon_rl import move_log
from pokemon_rl.opponent_panel import PREVIEW_BASE, PREVIEWS, preview_lineup

OUT = ei.OUT / "preview-panel"
RUN = ei.RUN / "preview-panel"
GAMES = 4


def installer(arm):
    """Replacement for `ei.transfer_rival`: BC keeps its battle pilot, only its preview changes."""

    def install(match):
        if arm == "bc-native":
            return
        opp = copy.copy(match.opponent)  # shares BC's generator, as the default opponent does

        def preview(view, seed):
            lineup = preview_lineup(arm, seed)
            mons = list(view.team.values())
            for slot in map(int, lineup):
                mons[slot - 1]._selected_in_teampreview = True
            opp.lineup = lineup
            # Same battle sampling stream as BC's own preview leaves behind.
            opp.generator.manual_seed(seed + 1_000_000_000)
            return tuple(map(int, lineup))

        opp.preview = preview
        match.opponent = opp

    return install


def cells(s):
    for i, j, d, own, foe, _ in confirm.cells("primary", s):
        yield i, j, d, own, foe, PREVIEW_BASE + 10000 * i + 100 * j + 20 * d


def shard(arm, seed, i, j, d):
    return RUN / arm / f"s{seed}-{i}-{j}-{d}.csv"


def task(job):
    arm, seed, rnd, cell, games = job
    dest = shard(arm, seed, *cell[:3])
    if dest.exists():
        return
    ei.transfer_rival = installer(arm)
    with move_log.capture(ei) as logs:
        rows = ei.play_games(seed, rnd, "planner", cell, games, transfer=True)
    for k, r in enumerate(rows):
        r["opponent"] = f"bc-preview-{arm}"
        if arm != "bc-native":
            assert r["opp_lineup"] == preview_lineup(arm, r["sim"]), (arm, k)
    move_log.save(move_log.sidecar(dest), rows, logs)
    atomic_rows(dest, rows)


def score(jobs, arms, games, seeds, limit=None):
    lock = confirm.frozen()
    s = confirm.spec()
    todo = [
        (a, seed, lock["round"], c, games)
        for a in arms
        for seed in seeds
        for c in list(cells(s))[:limit]
        if not shard(a, seed, *c[:3]).exists()
    ]
    print(f"{lock['method']}: {len(todo)} shards to play", flush=True)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for k, _ in enumerate(pool.map(task, todo, chunksize=1), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} shards", flush=True)


def load(arm, games, s):
    a, b = s["confirmation_a"], s["confirmation_b"]
    x = np.full((len(SEEDS), len(a), len(b), 2, games), np.nan)
    rows = []
    for si, seed in enumerate(SEEDS):
        for i, j, d, *_ in cells(s):
            with shard(arm, seed, i, j, d).open() as h:
                part = list(csv.DictReader(h))
            assert len(part) == games, f"{arm} s{seed}-{i}-{j}-{d}: {len(part)} games"
            for k, r in enumerate(part):
                x[si, i, j, d, k] = r["reward"] == "1"
                rows.append(r)
    assert np.isfinite(x).all()
    return x, rows


def report(arms, games):
    confirm.frozen()
    s = confirm.spec()
    data = {a: load(a, games, s) for a in arms}
    out, rows = [], []
    base = data["bc-native"][0] if "bc-native" in data else None
    for a in arms:
        x, part = data[a]
        rows.extend(part)
        lo, hi = interval(x.mean(3))
        row = dict(arm=a, wins=int(x.sum()), games=x.size, win_pct=100 * x.mean(), low=lo, high=hi)
        if base is not None and a != "bc-native":
            # Same seeds, seats and planner; only the opponent's preview differs.
            dlo, dhi = interval((x - base).mean(3))
            row |= dict(change_vs_native=100 * (x - base).mean(), change_low=dlo, change_high=dhi)
        out.append(row)
        print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # The reference arm has no change columns; give every row the same columns.
    out = [{k: r.get(k, "") for k in dict.fromkeys(k for r in out for k in r)} for r in out]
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
    p.add_argument("--arms", nargs="+", default=list(PREVIEWS), choices=PREVIEWS)
    p.add_argument("--games", type=int, default=GAMES)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--limit", type=int, help="smoke test: only the first N cells")
    a = p.parse_args()
    if a.stage == "score":
        score(a.jobs, a.arms, a.games, a.seeds, a.limit)
    else:
        report(a.arms, a.games)


if __name__ == "__main__":
    main()
