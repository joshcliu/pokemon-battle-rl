"""Independently repeat 2x2 joint-action payoffs with a larger per-action sample."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_mb_joint_identifiability as ident
import example_mb_visited_coordination as example
import mb_visited_transformer_data as data

NAME="sketch5-mb-repeat-joint-rectangles"
RUN=data.league.ROOT/"runs"/NAME
OUT=data.league.ROOT/"results"/NAME


def fixtures():
    cases=[]
    for f in data.pick_fixtures():
        if not f["validation"]:
            continue
        r=data.load_root(f["spec"][0]);p=r["paths"]["searched"]
        _,_,rects=ident.design(p["actions"])
        if not rects:
            continue
        top=int(p["base"].argmax())
        rect=min(rects,key=lambda ix:(top not in ix,-float(min(p["base"][ix])),ix))
        cases.append(dict(index=r["index"],sim=r["sim"],own=r["own"],foe=r["foe"],seat=r["seat"],op=r["op"],seed=r["seed"],
                     rect=rect,orders=[p["orders"][k] for k in rect],base=p["base"][rect].tolist(),includes_parent=top in rect,
                     turn=p["turn"],digest=p["digest"],lineup=r["lineup"],opp_lineup=r["opp_lineup"]))
    assert len(cases)==27
    return cases


def ending(i,route,d,c):
    assert route=="searched" and 4<=d<20
    return RUN/"terminal"/str(i)/f"{d}-{c}.json"


def simulate(task):
    r,d=task
    with patch.object(data,"ending_path",ending),patch.object(data,"label_source",lambda r,route,col:(route,None)):
        data.simulate((r["index"],"searched",d,r["rect"]))


def ranks(y,rank):
    return int(rank[np.flatnonzero(y[rank]>=y.max()-1e-9)[0]])


def differences(row):
    a=row.reshape(2,2)
    return (a[0]-a[1],a[:,0]-a[:,1])


def analyze(cases):
    rows=[]
    for r in cases:
        y=[]
        for d in range(4,20):
            res=[data.read(ending(r["index"],"searched",d,c)) for c in r["rect"]]
            assert all(v["digest"]==r["digest"] and v["order"]==order and v["draw"]==d for v,order in zip(res,r["orders"],strict=True))
            y.append([v["score"] for v in res])
        y=np.asarray(y)
        assert y.shape==(16,4) and np.isin(y,[0.,.5,1.]).all()
        rank=np.argsort(-np.asarray(r["base"]),kind="stable");parent=rank[0]
        design=np.array([[0,0],[0,1],[1,0],[1,1]])
        proj,dimension,_=ident.design(design)
        assert dimension==1
        scores={}
        for n in (2,4,8):
            gains=[]
            for train,test in ((y[:8],y[8:]),(y[8:],y[:8])):
                z=test.mean(0)
                for take in combinations(range(8),n):
                    learn=train[list(take)].mean(0)
                    unrestricted,add=ranks(learn,rank),ranks(proj@learn,rank)
                    gains.append([z[unrestricted]-z[parent],z[add]-z[parent],z[unrestricted]-z[add]])
            scores[n]=np.mean(gains,axis=0).tolist()
        halves=[differences(half.mean(0)) for half in (y[:8],y[8:])]
        flags=[]
        for slot,(x,z) in enumerate(zip(*halves,strict=True)):
            flags.append(dict(slot=slot,first=x.tolist(),second=z.tolist(),
                  first_reversal=bool(np.prod(x)<0),second_reversal=bool(np.prod(z)<0),
                  repeats=bool(np.prod(x)<0 and (x*z>0).all())))
        rows.append({**r,"outcomes":y.tolist(),"scores":scores,"slots":flags})
    w=data.read(data.league.OUT/"weights.json")["weights"]
    included={op:v for op,v in w.items() if any(r["op"]==op for r in rows)}
    total=sum(included.values());weights={op:v/total for op,v in included.items()}
    estimates={}
    for n in (2,4,8):
        mean=np.zeros(3);boot=np.zeros((20000,3));rng=np.random.default_rng(8660633)
        for op,weight in weights.items():
            x=np.asarray([r["scores"][n] for r in rows if r["op"]==op])
            mean+=weight*x.mean(0);boot+=weight*x[rng.integers(0,len(x),(len(boot),len(x)))].mean(1)
        estimates[n]={name:dict(estimate=float(mean[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
                      for j,name in enumerate(("joint","additive","joint_minus_additive"))}
    rep=[r for r in rows if any(s["repeats"] for s in r["slots"])]
    chosen=min(rep,key=lambda x:x["sim"]) if rep else None
    if chosen:
        chosen={**chosen,"public_board":example.board_state(data.load_root(chosen["index"]),"searched")}
    output=dict(positions=len(rows),additional_terminal_games=16*4*len(rows),included_weights=weights,estimates=estimates,
             original_parent_in_rectangle=sum(r["includes_parent"] for r in rows),
             strict_first_half_slot_reversals=sum(s["first_reversal"] for r in rows for s in r["slots"]),
             strict_second_half_slot_reversals=sum(s["second_reversal"] for r in rows for s in r["slots"]),
             repeated_slot_reversals=sum(s["repeats"] for r in rows for s in r["slots"]),boards_with_repeated_reversal=len(rep),
             example=chosen,fixtures=rows)
    data.league.v1.save(OUT/"verified.json",output)
    print({k:v for k,v in output.items() if k not in ("fixtures","example")},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=12)
    args=ap.parse_args()
    data.probe.init()
    cases=fixtures()
    files=(Path(__file__),OUT/"protocol.md",data.OUT/"data.json",Path(data.__file__),Path(ident.__file__))
    data.league.write_locked(OUT/"inputs.json",dict(fixtures=cases,sources={str(p.relative_to(data.league.ROOT)):data.league.v1.filehash(p) for p in files}))
    work=[(r,d) for r in cases for d in range(4,20) if any(not ending(r["index"],"searched",d,c).exists() for c in r["rect"])]
    shuffled=np.random.default_rng(813025).permutation(len(work))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.probe.init) as pool:
        for i,_ in enumerate(pool.map(simulate,[work[j] for j in shuffled]),1):
            if i%48==0 or i==len(work):
                print(i,"/",len(work),flush=True)
    analyze(cases)

