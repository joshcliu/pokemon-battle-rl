"""Screen two offline joint policies on full reciprocal games and confirm qualifying challengers."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import train_mb_joint_iql as trainer
from compare_mb_benchmark_league import compare
from report_mb_benchmark_league import read_rows, score

data = trainer.data
league = data.league
PARENT = "round2-heuristic"


def label(arm):
    return "mb70-" + arm + "-heuristic"


def play(job):
    arm, task = job
    def factory(kind, seed, own, foe, role, checkpoint=None):
        if role != "candidate" or arm=="parent":
            return trainer.ORIGINAL(kind,seed,own,foe,role,checkpoint)
        return trainer.policy(seed,own,foe,kind,arm)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def schedule(arms, panel, workers):
    todo = []
    for arm in arms:
        args = SimpleNamespace(mode="heuristic",label=PARENT if arm=="parent" else label(arm),
                checkpoint=None if arm=="parent" else str(trainer.checkpoint("{seed}",arm)),seeds=data.SEEDS,panel=panel)
        _, tasks = league.prepare(args)
        todo.extend((arm,t) for t in tasks)
    todo.sort(key=lambda x:(-league.OPPONENTS.index(x[1][6]),x[1][4],x[0]))
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),initializer=data.logged.base.init) as pool:
        for n,_ in enumerate(pool.map(play,todo),1):
            if n%64==0 or n==len(todo):
                print(n,"/",len(todo),flush=True)


def verify(arm,panel,n):
    seeds = list(data.SEEDS)
    scores = score(label(arm),panel,seeds)
    candidate = read_rows(label(arm),panel,seeds)
    parent = read_rows(PARENT,panel,seeds)
    assert len(candidate)==len(parent)==scores["games"]==n
    for a,b in zip(candidate,parent,strict=True):
        assert all(a[k]==b[k] for k in ("opponent","own","foe","sim","seat","seed","lineup","opp_lineup"))
    weights = data.read(league.OUT/"weights.json")["weights"]
    replay = sum(weights[r["opponent"]]*(1+r["reward"])/2 for r in candidate)*len(weights)/n
    assert np.isclose(replay,scores["weighted_score"])
    return {**scores,"against_parent":compare(PARENT,label(arm),panel,seeds)}


def main(workers):
    data.logged.base.init()
    replay_check = data.read(data.OUT/"replay-check.json")
    assert {r["side"] for r in replay_check["fixtures"]} == {"p1", "p2"}
    refs = [Path(__file__), Path(data.__file__), Path(trainer.__file__), data.OUT/"protocol.md",
            data.OUT/"replay-check.json", league.OUT/"weights.json", league.OUT/"protocol.json", Path(trainer.trust.__file__)]
    for seed in data.SEEDS:
        meta = data.read(data.OUT/f"data-{seed}.json")
        assert len(meta["sources"])==512
        for p,sha in meta["sources"].items():
            assert league.v1.filehash(league.ROOT/p)==sha
        refs.extend([data.OUT/f"fit-{seed}.json", data.OUT/f"data-{seed}.json", data.logged.ei.round_dir(2)/f"policy-{seed}.pt",
                     *(trainer.checkpoint(seed,arm) for arm in trainer.ARMS)])
    inputs = {str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in refs}
    league.write_locked(data.OUT/"inputs.json",inputs)
    schedule(trainer.ARMS,"screen",workers)
    screen = {a:verify(a,"screen",640) for a in trainer.ARMS}
    league.v1.save(data.OUT/"screen.json",screen)
    direct = compare(label(trainer.ARMS[0]),label(trainer.ARMS[1]),"screen",list(data.SEEDS))
    promoted = [a for a in trainer.ARMS if screen[a]["weighted_score"]>=.70]
    confirms = {}
    if promoted:
        schedule(["parent",*promoted],"full",workers)
        with patch.dict(league.PANELS,{"confirmation":(5,9)}):
            for a in promoted:
                confirms[a]=verify(a,"confirmation",1280)
    assert all(league.v1.filehash(league.ROOT/p)==sha for p,sha in inputs.items())
    outcome = dict(screen=screen, iql_minus_clone=direct, independent_confirmation=confirms)
    league.v1.save(data.OUT/"verified.json",outcome)
    print({a:s["weighted_score"] for a,s in screen.items()},direct["weighted_delta"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=12)
    main(ap.parse_args().jobs)

