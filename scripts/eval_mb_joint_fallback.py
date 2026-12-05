"""Separately activate the learned choice after a search and on an unforecastable request."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import train_mb_visited_transformer as parent
from compare_mb_benchmark_league import compare
from eval_mb_joint_iql import label,verify
from report_mb_benchmark_league import interval,read_rows,score

data=parent.data
league=data.league
NAME="sketch5-mb-joint-fallback"
OUT=league.ROOT/"results"/NAME
RUN=league.ROOT/"runs"/NAME
ARMS=("jointsearchonly","jointfallbackonly")
BOTH="visitedtransformer"


def version(arm):
    return OUT/f"{arm}-" "{seed}.json"


def policy(seed,own,foe,arm):
    play=parent.policy(seed,own,foe,"heuristic",BOTH)
    model=parent.trained(seed,BOTH)
    def unchanged_fallback(_model,_seed,_raw,_view,default=None):
        assert default is not None
        return default
    def unchanged_search(q,x,base,valid):
        return torch.zeros_like(base)
    @torch.no_grad()
    def choose(m,v,obs):
        switch=(patch.object(parent,"actor_action",unchanged_fallback) if arm==ARMS[0]
                else patch.object(model,"searched",unchanged_search))
        with switch:
            return play(m,v,obs)
    return choose


def play(job):
    arm,task=job
    def factory(kind,seed,own,foe,role,checkpoint=None):
        if arm=="parent" or role!="candidate":
            return parent.ORIGINAL(kind,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe,arm)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def run(arms,panel,jobs):
    work=[]
    for arm in arms:
        ck=None if arm=="parent" else str(version(arm))
        key="round2-heuristic" if arm=="parent" else label(arm)
        _,games=league.prepare(SimpleNamespace(mode="heuristic",label=key,seeds=data.SEEDS,checkpoint=ck,panel=panel))
        work.extend((arm,g) for g in games)
    work.sort(key=lambda x:(-league.OPPONENTS.index(x[1][6]),x[1][4],x[0]))
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.probe.init) as pool:
        for n,_ in enumerate(pool.map(play,work),1):
            if n%128==0 or n==len(work):
                print(n,"/",len(work),flush=True)


def main(jobs):
    data.probe.init()
    original=data.read(data.OUT/"verified.json")
    refs=[Path(__file__),Path(parent.__file__),OUT/"protocol.md",data.OUT/"verified.json",league.OUT/"protocol.json",league.OUT/"weights.json"]
    for seed in data.SEEDS:
        state=parent.checkpoint(seed,BOTH)
        refs.append(state)
        for arm in ARMS:
            p=Path(str(version(arm)).format(seed=seed))
            league.write_locked(p,dict(arm=arm,seed=seed,source=league.v1.filehash(Path(__file__)),checkpoint=league.v1.filehash(state)))
            refs.append(p)
    lock={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in refs}
    league.write_locked(OUT/"inputs.json",lock)
    run(ARMS,"screen",jobs)
    scores={a:verify(a,"screen",640) for a in ARMS}
    seeds=list(data.SEEDS)
    labels=["round2-heuristic",label(ARMS[0]),label(ARMS[1]),label(BOTH)]
    measures={x:compare(labels[i],labels[j],"screen",seeds) for x,i,j in (
        ("rerank_only",0,1),("fallback_only",0,2),("rerank_when_fallback_on",2,3),("fallback_when_rerank_on",1,3))}
    rows=[read_rows(k,"screen",seeds) for k in labels]
    cells={};weights=data.read(league.OUT/"weights.json")["weights"]
    for states in zip(*rows,strict=True):
        assert len({(r["shift"],r["pair"],r["direction"],r["sim"],r["opponent"],r["lineup"],r["opp_lineup"]) for r in states})==1
        a,b,c,d=states
        delta=(d["reward"]-b["reward"]-c["reward"]+a["reward"])/2
        key=(a["shift"],a["pair"])
        cells[key]=cells.get(key,0.)+weights[a["opponent"]]*delta/(2*len(seeds))
    result=dict(screen=scores,both_on_score=original["league"][BOTH]["heuristic"]["win_score"],
                comparisons=measures,interaction=dict(estimate=float(np.mean(list(cells.values()))),paired_95=interval(cells)))
    promoted=[arm for arm in ARMS if scores[arm]["weighted_score"]>=.70]
    if promoted:
        run(["parent",*promoted],"full",jobs)
        with patch.dict(league.PANELS,{"confirmation":(5,9)}):
            result["confirmation"]={a:verify(a,"confirmation",1280) for a in promoted}
    assert all(league.v1.filehash(league.ROOT/p)==sha for p,sha in lock.items())
    league.v1.save(OUT/"verified.json",result)
    print({a:s["weighted_score"] for a,s in scores.items()},result["interaction"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=30)
    main(ap.parse_args().jobs)

