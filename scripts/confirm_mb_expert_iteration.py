"""Freeze, run and audit the third prospective test: expert iteration vs frozen reply-deep.

Stages (run in order; each refuses to run on a changed freeze):
  fixture  play the three methods on one training matchup and check they are matched
  freeze   pick the round named by the locked protocol's rule and hash every asset
  score    play the reserved matrix; every game is played by the candidate, the frozen
           reply-deep planner (incumbent) and the native sampled PPO (baseline)
  report   audit all games and write results.csv, matchups.csv and games.csv.gz

The pool comes from `scripts/lock_mb_expert_iteration.cjs`, drawn before any freeze.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mb_expert_iteration as ei
import numpy as np
from mb_opponent_search import score as reply_deep
from mb_policy_iteration_eval import SEEDS
from mb_policy_iteration_eval import score as native_score
from mb_policy_transfer import score as native_transfer
from report_mb_policy_iteration import interval
from vgc_posttrain import ROOT, atomic_rows

from pokemon_rl.expert_iteration import assert_disjoint, select_round

OUT = ei.OUT
PROTOCOL = OUT / "protocol.json"
LOCK = OUT / "confirmation" / "candidate.json"
INCUMBENT_LOCK = ei.SEARCH / "confirmation" / "candidate.json"
INCUMBENT = "reply-deep"
NATIVE = "native"
SPLITS = ("primary", "custom", "transfer")
GAMES = 16
MIN_GAIN = 0.01  # the candidate must beat the round-0 replay by >= 1 point on development


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def spec():
    s = json.loads(PROTOCOL.read_text())
    for path, h in s["fresh_roster_sha256"].items():
        assert digest(ROOT / path) == h, f"reserved roster changed: {path}"
    reserved = s["confirmation_a"] + s["confirmation_b"]
    assert_disjoint(s["own_train"] + s["foe_train"], reserved)
    assert_disjoint(s["development_a"] + s["development_b"], reserved)
    return s


def dev_wins(rnd):
    """Planner wins on the 2,048 development games, or None if that round was not scored."""
    files = [OUT / "scores" / f"development-planner-round-{rnd}-{s}.csv" for s in SEEDS]
    if not all(f.exists() for f in files):
        return None
    wins, games = 0, 0
    for f in files:
        with f.open() as h:
            rows = list(csv.DictReader(h))
        assert len(rows) == ei.EVAL_GAMES * len(list(ei.schedule("validation")))
        wins += sum(r["reward"] == "1" for r in rows)
        games += len(rows)
    return wins, games, {str(f.relative_to(ROOT)): digest(f) for f in files}


def candidate_assets(rnd):
    paths = [
        ei.round_dir(rnd) / f"{kind}-{s}.{ext}"
        for s in SEEDS
        for kind, ext in (("policy", "pt"), ("value", "npy"))
    ]
    paths += [
        PROTOCOL,
        Path(__file__),
        ROOT / "scripts/mb_expert_iteration.py",
        ROOT / "src/pokemon_rl/expert_iteration.py",
        ROOT / "scripts/mb_opponent_search.py",
        ROOT / "simulator/public_reply_search.cjs",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def incumbent_weights():
    """The frozen reply-deep weights must be the ones its own test used."""
    frozen = json.loads(INCUMBENT_LOCK.read_text())["frozen_assets"]
    weights = {p: h for p, h in frozen.items() if p.startswith("runs/")}
    for p, h in weights.items():
        assert digest(ROOT / p) == h, f"reply-deep weight changed: {p}"
    return weights


def choose():
    """Apply the locked selection rule to the development results on this machine."""
    base = dev_wins(0)
    assert base, "round-0 development replay missing"
    scored = {r: dev_wins(r) for r in (1, 2, 3)}
    scored = {r: w for r, w in scored.items() if w}
    best, gain = select_round(base[:2], {r: w[:2] for r, w in scored.items()})
    return best, gain, base, scored


def freeze():
    s = spec()
    best, gain, base, scored = choose()
    if gain < MIN_GAIN:
        raise SystemExit(
            f"Miss: best round {best} gains {100 * gain:.2f} points on development "
            f"(< {100 * MIN_GAIN:.0f}); report it and do not score the reserved test."
        )
    lock = dict(
        method=f"ei-planner-round-{best}",
        round=best,
        development_wins={str(r): w[0] for r, w in {0: base, **scored}.items()},
        development_games=base[1],
        development_files={k: v for w in (base, *scored.values()) for k, v in w[2].items()},
        frozen_assets=candidate_assets(best),
        incumbent=INCUMBENT,
        incumbent_weights=incumbent_weights(),
        controls=[NATIVE, INCUMBENT],
        training_seeds=SEEDS,
        simulation_bases=s["simulation_bases"],
    )
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if not LOCK.exists():
        with tempfile.NamedTemporaryFile("w", dir=LOCK.parent, delete=False) as f:
            json.dump(lock, f, indent=2, sort_keys=True)
            f.write("\n")
        try:
            os.link(f.name, LOCK)
        except FileExistsError:
            pass
        finally:
            Path(f.name).unlink()
    assert json.loads(LOCK.read_text()) == lock, "a different candidate is already frozen"
    print("Frozen", lock["method"], lock["development_wins"], flush=True)
    return lock


def frozen():
    """Re-verify the freeze before any scoring or reporting."""
    spec()
    lock = json.loads(LOCK.read_text())
    for p, h in lock["frozen_assets"].items():
        assert digest(ROOT / p) == h, f"frozen asset changed: {p}"
    assert incumbent_weights() == lock["incumbent_weights"]
    return lock


def teams(split, s):
    a, b = s["confirmation_a"], s["confirmation_b"]
    return ([s["custom"]], a + b, 1) if split == "custom" else (a, b, 2)


def cells(split, s):
    a, b, directions = teams(split, s)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            for d in range(directions):
                own, foe = (y, x) if d else (x, y)
                start = s["simulation_bases"][split] + 10000 * i + 100 * j + 20 * d
                yield i, j, d, own, foe, start


def shard(run, split, method, seed, i, j, d):
    return run / "confirmation-games" / split / method / f"s{seed}-{i}-{j}-{d}.csv"


def play(split, method, rnd, seed, cell, games=GAMES):
    transfer = split == "transfer"
    if method == INCUMBENT:
        return reply_deep((seed, cell, INCUMBENT, games), transfer=transfer)
    if method == NATIVE:
        i, j, d, own, foe, start = cell
        rows = []
        for block in range(0, games, 8):  # the native scorers play 8 games per call
            part = (i, j, d, own, foe, start + block)
            batch = (
                native_transfer((seed, NATIVE, part))
                if transfer
                else native_score((NATIVE, seed, part))
            )
            for r in batch:
                r["k"] += block
            rows.extend(batch)
        return rows[:games]
    return ei.play_games(seed, rnd, "planner", cell, games, transfer=transfer)


def matched(task):
    run, split, method, rnd, seed, cell, games = task
    i, j, d, *_ = cell
    for m in (method, INCUMBENT, NATIVE):
        dest = shard(run, split, m, seed, i, j, d)
        if not dest.exists():
            rows = play(split, m, rnd, seed, cell, games)
            assert len(rows) == games
            atomic_rows(dest, rows)


def check_rows(rows, split, method, seed, cell, games):
    i, j, d, own, foe, start = cell
    assert len(rows) == games
    for k, r in enumerate(rows):
        assert (int(r["training_seed"]), r["method"]) == (seed, method)
        assert (int(r["sim"]), r["side"]) == (start + k, ("p1", "p2")[k % 2])
        assert (r["own"], r["foe"]) == (Path(own).stem, Path(foe).stem)
        assert (int(r["i"]), int(r["j"]), int(r["direction"]), int(r["k"])) == (i, j, d, k)
        assert r["reward"] in ("-1", "0", "1") and int(r["turns"]) > 0
        if split == "transfer":
            assert r["opponent"] == "shared-2-262144-normal"
        for col in ("lineup", "opp_lineup"):
            assert len(r[col]) == len(set(r[col])) == 4 and set(r[col]) <= set("123456")


def fixture():
    """Training-roster smoke test: all three methods, every split, matched lineups."""
    s = spec()
    own, foe = s["own_train"][0], s["foe_train"][0]
    with tempfile.TemporaryDirectory(dir=ei.RUN) as scratch:
        run = Path(scratch)
        for n, split in enumerate(SPLITS):
            cell = (0, 0, 0, own, foe, 666200000 + 100 * n)
            matched((run, split, "ei-planner-round-1", 1, 2, cell, 2))
            rec = {
                m: list(csv.DictReader(shard(run, split, m, 2, 0, 0, 0).open()))
                for m in ("ei-planner-round-1", INCUMBENT, NATIVE)
            }
            for m, rows in rec.items():
                check_rows(rows, split, m, 2, cell, 2)
            for a, b, c in zip(*rec.values(), strict=True):
                assert a["opp_lineup"] == b["opp_lineup"] == c["opp_lineup"]
                assert a["lineup"] == b["lineup"], "candidate and reply-deep previews differ"
            print("Training fixture matched", split, flush=True)


def report():
    s, lock = spec(), frozen()
    method = lock["method"]
    run = ei.RUN
    summary, matchups, games = [], [], []
    for split in SPLITS:
        a, b, directions = teams(split, s)
        vectors = {}
        for m in (NATIVE, INCUMBENT, method):
            x = np.full((len(SEEDS), len(a), len(b), directions, GAMES), np.nan)
            for si, seed in enumerate(SEEDS):
                for cell in cells(split, s):
                    i, j, d, *_ = cell
                    with shard(run, split, m, seed, i, j, d).open() as h:
                        rows = list(csv.DictReader(h))
                    check_rows(rows, split, m, seed, cell, GAMES)
                    for k, r in enumerate(rows):
                        x[si, i, j, d, k] = r["reward"] == "1"
                        games.append(dict(split=split, **r))
            assert np.isfinite(x).all()
            avg = x.mean(3)
            vectors[m] = avg
            lo, hi = interval(avg)
            row = dict(
                split=split,
                method=m,
                wins=int(x.sum()),
                games=x.size,
                win_pct=100 * x.mean(),
                lo95=lo,
                hi95=hi,
                seeds=" / ".join(f"{100 * z.mean():.2f}" for z in x),
            )
            for name, control in (("baseline", NATIVE), ("incumbent", INCUMBENT)):
                delta = avg - vectors[control] if control in vectors and m != control else None
                row[name + "_gain"] = 100 * delta.mean() if delta is not None else ""
                row[name + "_lo95"], row[name + "_hi95"] = (
                    interval(delta) if delta is not None else ("", "")
                )
            summary.append(row)
            for i, j, d, own, foe, _ in cells(split, s):
                z = x[:, i, j, d]
                matchups.append(
                    dict(
                        split=split,
                        method=m,
                        own=Path(own).stem,
                        foe=Path(foe).stem,
                        wins=int(z.sum()),
                        games=z.size,
                    )
                )
    # Matched design: the same opponent lineup in every method's game, same preview for
    # the two planners.
    key = {}
    for g in games:
        k = (g["split"], g["training_seed"], g["i"], g["j"], g["direction"], g["k"])
        opp, own = key.setdefault(k, (g["opp_lineup"], {}))
        assert g["opp_lineup"] == opp
        own[g["method"]] = g["lineup"]
    assert all(v[1][method] == v[1][INCUMBENT] for v in key.values())
    fields = sorted({f for g in games for f in g})
    archive = LOCK.parent / "games.csv.gz"
    with (
        archive.with_suffix(".tmp").open("wb") as raw,
        gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(games)
    archive.with_suffix(".tmp").replace(archive)
    atomic_rows(LOCK.parent / "results.csv", summary)
    atomic_rows(LOCK.parent / "matchups.csv", matchups)
    print("Audited", len(games), "games", digest(archive), flush=True)
    for row in summary:
        print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fixture", "freeze", "score", "report"))
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = p.parse_args()
    if args.stage == "fixture":
        fixture()
    elif args.stage == "freeze":
        freeze()
    elif args.stage == "report":
        report()
    else:
        s, lock = spec(), frozen()
        assert set(args.seeds) <= set(SEEDS)
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for split in args.splits:
                tasks = [
                    (ei.RUN, split, lock["method"], lock["round"], seed, c, GAMES)
                    for seed in args.seeds
                    for c in cells(split, s)
                ]
                for k, _ in enumerate(pool.map(matched, tasks)):
                    if (k + 1) % 32 == 0:
                        print(split, k + 1, "of", len(tasks), "matched groups", flush=True)
        if set(args.seeds) == set(SEEDS) and set(args.splits) == set(SPLITS):
            report()
