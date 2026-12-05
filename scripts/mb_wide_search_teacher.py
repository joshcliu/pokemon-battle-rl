"""Training-roster test of a wider search teacher for learning better joint-action proposals."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
import train_mb_search_policy_ppo as source
from train_mb_pair_ppo import init
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-wide-teacher"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
GAMES=144
WIDTHS=(8,24)

def fixture(i):
    rng=np.random.default_rng([991430,i//2])
    a,b=map(str,rng.choice(source.rosters(),2,replace=False))
    if i%2:a,b=b,a
    order=(*league.OPPONENTS[:3],*([league.OLD[0]]*3),*([league.OLD[1]]*3))
    return a,b,("p1","p2")[(i//2+i%2)%2],order[(i//2)%9],2+(i//2)%4,1747000000+i

def config(width):
    default,worlds,weights=ei.CONFIGS[ei.MODE]
    assert default==8 and worlds==8 and len(weights)==3
    return patch.dict(ei.CONFIGS,{ei.MODE:(width,worlds,weights)})

def path(i,width):return RUN/"games"/f"{i}-{width}.json"

@torch.no_grad()
def play(job):
    i,width=job;file=path(i,width)
    if file.exists():return
    own,foe,seat,op,seed,sim=fixture(i)
    actor=ei.policy(seed,2);leaf=ei.leaf_value(seed,2)
    _,prior=ei.public_info(own,foe,seed)
    engine=league.backend("heuristic","candidate")
    m=Match();league.league_opponent(m,op,own,foe);m.reset(own,foe,sim,seat,preview="native")
    extra=searched=0
    while True:
        raw=batch_obs(m.obs())
        with config(width),patch.object(ei,"engine",lambda:engine):
            result=ei.plan(actor,raw,m.view,seed,prior,leaf)
        if result["ids"] is not None:
            idx=result["ids"];scores=result["values"]+result["gap"]
            chosen=int(scores.argmax());extra+=int(chosen>=8);searched+=1
            if i<8 and width==24 and searched==1:
                with config(8),patch.object(ei,"engine",lambda:engine):
                    baseline=ei.plan(actor,raw,m.view,seed,prior,leaf)
                assert idx[:8]==baseline["ids"]
                np.testing.assert_allclose(result["values"][:8],baseline["values"],atol=1e-10)
                np.testing.assert_allclose(result["gap"][:8],baseline["gap"],atol=1e-10)
        done,r=m.step(result["action"])
        if done:break
    league.v1.save(file,dict(index=i,width=width,seed=seed,sim=sim,own=Path(own).stem,foe=Path(foe).stem,
        op=op,seat=seat,lineup=m.lineup,opp_lineup=m.opponent.lineup,reward=r,extra=extra,searched=searched))

def report():
    both={w:[json.loads(path(i,w).read_text()) for i in range(GAMES)] for w in WIDTHS}
    weights=json.loads((league.OUT/"weights.json").read_text())["weights"]
    per={};pair_deltas=np.zeros(GAMES//2)
    for op in league.OPPONENTS:
        ids=[i for i,r in enumerate(both[8]) if r["op"]==op]
        totals=[]
        for i in ids:
            a,b=both[8][i],both[24][i]
            assert all(a[k]==b[k] for k in ("seed","sim","own","foe","op","seat","lineup","opp_lineup"))
            pair_deltas[i//2]+=weights[op]*(b["reward"]-a["reward"])/2*(GAMES//2)/len(ids)
        for w in WIDTHS:totals.append(float(np.mean([(both[w][i]["reward"]+1)/2 for i in ids])))
        per[op]=dict(games=len(ids),parent=totals[0],wide=totals[1])
    # Stratify by opponent and resample reciprocal roster pairs within each stratum.
    rng=np.random.default_rng(902014)
    boot=np.zeros(15000)
    for op,w in weights.items():
        ids=[i for i in range(0,GAMES,2) if both[8][i]["op"]==op]
        diffs=np.array([sum((both[24][j]["reward"]-both[8][j]["reward"])/2 for j in (i,i+1))/2 for i in ids])
        boot+=w*diffs[rng.integers(len(ids),size=(len(boot),len(ids)))].mean(1)
    agg={k:sum(weights[op]*per[op][k] for op in weights) for k in ("parent","wide")}
    extra=sum(r["extra"] for r in both[24]);searched=sum(r["searched"] for r in both[24])
    summary=dict(**agg,delta=agg["wide"]-agg["parent"],paired_95=np.quantile(boot,[.025,.975]).tolist(),
         outside_eight=extra,searched=searched,per_opponent=per,rows=both)
    league.v1.save(OUT/"teacher.json",summary)
    print(agg,summary["delta"],summary["paired_95"],extra,searched,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=16);ap.add_argument("--games",type=int,default=GAMES)
    args=ap.parse_args();init()
    league.write_locked(OUT/"inputs.json",dict(widths=WIDTHS,games=GAMES,source=league.v1.filehash(Path(__file__)),
         protocol=league.v1.filehash(OUT/"protocol.md"),rosters=league.v1.filehash(source.OUT/"teams.json"),
         league=league.v1.filehash(league.OUT/"protocol.json")))
    jobs=[(i,w) for i in range(args.games) for w in reversed(WIDTHS)]
    jobs.sort(key=lambda j:-league.OPPONENTS.index(fixture(j[0])[3]))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(play,jobs),1):
            if n%24==0 or n==len(jobs):print(n,"/",len(jobs),flush=True)
    if args.games==GAMES:report()

