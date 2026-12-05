"""Expand and verify native terminal labels on the narrow study's exact 374 first disagreements."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import mb_full_menu_credit as full

wide, study, data, league = full.wide, full.study, full.data, full.league
NAME = "sketch5-mb-full-menu-374"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
LABELS = OUT/"labels"


@contextmanager
def locations():
    # The archived algorithms take their input and output paths from their module.
    with (patch.object(full, "OUT", OUT), patch.object(full, "RUN", RUN),
          patch.object(wide, "OUT", LABELS), patch.object(wide, "RUN", RUN)):
        yield


def lock():
    inventory = data.read(study.OUT/"training-rollins.json")
    rows = [r for r in inventory if r["disagreements"]]
    narrow = data.read(study.OUT/"firstdisagreementheads.json")
    original = data.read(full.OUT/"inputs.json")
    old = {r["index"]: r for r in original["training"]}
    assert len(inventory) == 1024 and len(rows) == 374 and len(old) == 64
    assert {r["index"] for r in rows} == {int(i) for i in narrow["folds"]}
    assert all(r == old[r["index"]] for r in rows if r["index"] in old)
    assert set(old).issubset(r["index"] for r in rows)
    matrix = data.read(study.OUT/"inputs.json")["matrix"]
    assert matrix == original["matrix"] and len(matrix) == 256
    train_teams = {league.v1.filehash(data.ROOT/r[k]) for r in rows for k in ("own", "foe")}
    test_teams = {league.v1.filehash(data.ROOT/r[k]) for r in matrix for k in ("own", "foe")}
    assert train_teams.isdisjoint(test_teams)
    sources = [Path(__file__), OUT/"protocol.md", Path(wide.__file__), Path(full.__file__),
               study.OUT/"training-rollins.json", study.OUT/"inputs.json", study.OUT/"firstdisagreementheads.json",
               full.OUT/"inputs.json", full.OUT/"recount.json", wide.OUT/"verified.json", league.OUT/"weights.json"]
    positions = []
    for r in rows:
        i = r["index"]
        b = study.rollout(i)["first"]
        assert b["frame"] == r["frames"][0] and b["digest"] and b["actions"][0][0] != b["actions"][1][1]
        positions.append(dict(index=i, frame=b["frame"], digest=b["digest"]))
        sources.append(study.recordpath(i))
    league.write_locked(OUT/"inputs.json", dict(training=rows, matrix=matrix, positions=positions,
                        reused=sorted(old), hashes=study.h.j.manifest(sources)))


def copy_verified(src, dst):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix+".copying")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    assert league.v1.filehash(src) == league.v1.filehash(dst)


def prepare():
    cfg = data.read(OUT/"inputs.json")
    for i in cfg["reused"]:
        for src in (full.boardpath(i), wide.menuspath(i), *[wide.drawpath(i, d) for d in wide.DRAWS]):
            copy_verified(src, RUN/src.parent.name/src.name)


def board(row):
    with locations():
        i = row["index"]
        if not wide.menuspath(i).exists():
            wide.restore(row)
        if not full.boardpath(i).exists():
            full.features(row)


def draw(task):
    with locations():
        wide.draw(task)


def collect(stage, jobs):
    rows = data.read(OUT/"inputs.json")["training"]
    if stage == "boards":
        prepare()
        with locations():
            tasks = [r for r in rows if not (full.boardpath(r["index"]).exists() and wide.menuspath(r["index"]).exists())]
        study.s.old.exp.pool(board, tasks, jobs)
        return
    tasks = []
    with locations():
        for r in rows:
            i = r["index"]
            menu = data.read(wide.menuspath(i))
            b = data.load_gzip(full.boardpath(i))
            assert b["row"] == r and menu["digest"] == b["digest"] == study.rollout(i)["first"]["digest"]
            # Front-load early, wider branches since they have more native battle turns left.
            for d in wide.DRAWS:
                if not wide.drawpath(i, d).exists():
                    weight = len(wide.new_orders(menu))/(1+menu["frame"]*.09)
                    tasks.append((weight, study.s.digest("full-menu-374-draw", i, d), r, d))
    tasks.sort(key=lambda t: (-t[0], t[1]))
    study.s.old.exp.pool(draw, [(r, d) for _, _, r, d in tasks], jobs)


def verify():
    cfg = data.read(OUT/"inputs.json")
    assert all(league.v1.filehash(data.ROOT/f) == h for f, h in cfg["hashes"].items())
    rows = []
    totals = {"all_labels": 0, "reused_labels": 0, "new_labels": 0, "new_parity_replays": 0}
    with locations():
        for r in cfg["training"]:
            i = r["index"]
            b = data.load_gzip(full.boardpath(i))
            packet = data.read(wide.menuspath(i))
            physical = set(wide.groups(packet)[2])
            native = wide.new_orders(packet)
            known = {tuple(a) for m in packet["original"] for a in m}
            reused = i in cfg["reused"]
            assert len(physical) >= 8 and set(native[1:]) == physical-known
            for d in wide.DRAWS:
                old = data.read(study.endpoint(i, packet["frame"], d))
                expanded = data.read(wide.drawpath(i, d))
                assert old["digest"] == expanded["digest"] == b["digest"] == packet["digest"]
                assert (expanded["index"], expanded["draw"], expanded["games"]) == (i, d, len(native))
                assert expanded["scores"][0][0] == old["scores"][0][0]
                assert set(expanded["scores"][0]).issubset((0., .5, 1.))
                totals["all_labels"] += len(physical)
                totals["reused_labels"] += len(physical) if reused else len(known)
                if not reused:
                    totals["new_labels"] += len(native)-1
                    totals["new_parity_replays"] += 1
            q = full.outcomes(b)
            assert all(np.isfinite(v).all() and len(v)==len(m["actions"]) for v,m in zip(q,b["menus"],strict=True))
            rows.append(dict(index=i, digest=b["digest"], width=len(physical), reused=reused))
    assert totals["new_parity_replays"] == (374-64)*3
    assert totals["all_labels"] == totals["reused_labels"]+totals["new_labels"]
    league.write_locked(LABELS/"verified.json", dict(counts=totals, rows=rows))
    print(totals, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lock","boards","draws","verify","fit"))
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()
    data.init()
    if a.stage in ("boards", "draws"):
        collect(a.stage, a.jobs)
    elif a.stage == "fit":
        with locations():
            full.train()
    elif a.stage == "verify":
        verify()
    else:
        lock()

