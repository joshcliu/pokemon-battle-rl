"""Collect matched incumbent and challenger trajectories and label their joint decisions."""
import argparse
import functools
import hashlib
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_crossed_policy_iteration as challenger
import mb_joint_search_value as search
from vgc_posttrain import players

cross=challenger.study
data,league=cross.data,cross.league
NAME="sketch5-mb-mixed-rollin"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ROUTES=("incumbent","challenger")
DRAWS=4


def init():
    cross.compatibility.study.RUN=RUN
    cross.compatibility.init()


def fixtures():
    used={r["index"] for r in cross.fixtures() if not r["validation"]}
    rng=np.random.default_rng(67920033)
    result=[]
    for op,n in zip(league.OPPONENTS,(12,10,10,32,32),strict=True):
        rows=[r for r in data.fixture_bank() if not r["validation"] and r["op"]==op and r["index"] not in used]
        assert len(rows)>=n
        result.extend(rows[k] for k in rng.permutation(len(rows))[:n])
    assert len(result)==96
    return result


def root_path(i,j):return RUN/"roots"/f"{i}-{j}.pkl.gz"
def end_path(i,j,route,d):return RUN/"endings"/f"{i}-{j}-{route}-{d}.json"


def options(raw,seed,view,result,record):
    actions=record["actions"];scores=np.asarray(record["base"]);best=actions.index(result["action"])
    alts=cross.alternatives(actions,scores,best)
    if not alts:return None
    _,ids=max(alts,key=lambda x:x[0])
    cells=[actions[i] for i in ids]
    orders=[league.text_choice(view,a).removeprefix("/choose ") for a in cells]
    return dict(actions=cells,orders=orders,scores=scores[ids].tolist(),world_features=record["features"][ids],
                original=result["action"],embedding=cross.embedding.semantic(seed,raw,cells))


@torch.no_grad()
def rollout(r,sim,route):
    own,foe,op,seed,seat=(r[k] for k in ("own","foe","op","seed","seat"))
    parent=cross.incumbent.policy(seed,own,foe,"modalreply")
    model=data.read(challenger.OUT/f"actor-{seed}.json")
    m=data.Match();league.league_opponent(m,op,own,foe);m.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700000000);eligible={};log=[]
    while True:
        public=m.obs();raw=data.batch_obs(public);digest=data.old.digest(public)
        node={};request=len(log)
        def plan(*args):
            res,record=search.capture(*args)
            if record is None:return res
            b=options(raw,seed,m.view,res,record)
            if b is None:return res
            b.update(request=request,turn=m.battle.turn,digest=digest,raw=public,
                     prefix=m.battle.input_log[2:].copy())
            eligible[request]=b
            z=challenger.value.design(b["embedding"],b["orders"],b["scores"])
            pick=challenger.choose(z,b["scores"],model)
            node.update(parent=b["actions"][0],suggestion=b["actions"][pick])
            return dict(res,action=b["actions"][pick] if route=="challenger" else b["actions"][0])
        with patch.object(league,"plan",plan):act=parent(m,m.view,raw)
        log.append(dict(digest=digest,turn=m.battle.turn,action=act,**node))
        done,reward=m.step(act)
        if done:break
    return dict(eligible=eligible,history=log,reward=reward,lineup=m.lineup,opp_lineup=m.opponent.lineup)


def choose_boards(games,rng):
    left,right=games
    histories=[g["history"] for g in games]
    divergence=next((i for i,(a,b) in enumerate(zip(*histories)) if a["action"]!=b["action"]),None)
    if divergence is None:
        assert histories[0]==histories[1] and left["reward"]==right["reward"]
    else:
        assert histories[0][divergence]["digest"]==histories[1][divergence]["digest"]
    pools=[g["eligible"] for g in games]
    if not all(pools):return divergence,None
    shared=sorted(set(pools[0])&set(pools[1]))
    different=[i for i in shared if divergence is not None and i>divergence and pools[0][i]["digest"]!=pools[1][i]["digest"]]
    if different or shared:
        k=int(rng.choice(different or shared));return divergence,[k,k]
    return divergence,[int(rng.choice(sorted(p))) for p in pools]


@torch.no_grad()
def collect(task):
    r,j=task;i=r["index"];dest=root_path(i,j)
    if dest.exists():return
    sim=1916280000+i*37+j
    games=[rollout(r,sim,route) for route in ROUTES]
    assert all(g["lineup"]==games[0]["lineup"] and g["opp_lineup"]==games[0]["opp_lineup"] for g in games)
    divergence,ids=choose_boards(games,np.random.default_rng([79210263,sim]))
    boards={}
    if ids:
        for route,g,k in zip(ROUTES,games,ids,strict=True):
            b=g["eligible"][k].copy();raw=data.batch_obs(b.pop("raw"));b.pop("embedding")
            b["embeddings"]={s:cross.embedding.semantic(s,raw,b["actions"]) for s in data.SEEDS}
            boards[route]=b
    data.save_gzip(dest,dict(**r,rep=j,sim=sim,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],
            eligible=[len(g["eligible"]) for g in games],reward=[g["reward"] for g in games],
            turns=[len(g["history"]) for g in games],divergence=divergence,boards=boards))


@functools.lru_cache(maxsize=32)
def root(i,j):return data.load_gzip(root_path(i,j))


def same(a,b):
    return a["digest"]==b["digest"] and a["prefix"]==b["prefix"] and a["orders"]==b["orders"]


def allocation(rows):
    rng=np.random.default_rng(79204329);matrix=[]
    for op in league.OPPONENTS:
        group=[r for r in rows if r["op"]==op and all(root(r["index"],j)["boards"] for j in (0,1))]
        assert group
        assigned=rng.permutation(np.arange(len(group))%2)
        for fixture,j_challenge in zip(group,assigned,strict=True):
            for j in (0,1):
                i=fixture["index"];g=root(i,j);a,b=[g["boards"][route] for route in ROUTES]
                mixed="challenger" if j==j_challenge else "incumbent"
                identical=same(a,b)
                matrix.append(dict(**fixture,rep=j,sim=g["sim"],lineup=g["lineup"],opp_lineup=g["opp_lineup"],
                    divergence=g["divergence"],eligible=g["eligible"],requests=[a["request"],b["request"]],
                    mixed=mixed,identical=identical,actual=("incumbent" if identical else mixed),
                    boards={k:{f:g["boards"][k][f] for f in ("digest","turn","orders")} for k in ROUTES}))
    assert sum(r["mixed"]=="challenger" for r in matrix)*2==len(matrix)
    return matrix


@torch.no_grad()
def finish(task):
    i,j,route,draw=task;dest=end_path(i,j,route,draw)
    if dest.exists():return
    g=root(i,j);b=g["boards"][route]
    own,foe,seat,op,seed,sim=(g[k] for k in ("own","foe","seat","op","seed","sim"))
    actor=cross.incumbent.policy(seed,own,foe,"modalreply")
    with patch.object(data.old.probe,"RUN",RUN):m=data.old.probe.branch_match()
    m.opponent=players()[1];league.league_opponent(m,op,own,foe)
    key=hashlib.sha256(f"mixed-rollin-{sim}-{draw}".encode()).digest()
    y=[]
    for act in b["actions"]:
        m.reset(own,foe,sim,seat,preview="native")
        assert (m.lineup,m.opponent.lineup)==(g["lineup"],g["opp_lineup"])
        for step in b["prefix"]:m.battle.step(step["choices"])
        assert m.battle.turn==b["turn"] and cross.replay.observation(m)==b["digest"]
        m.requests=len(b["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        seed2=int.from_bytes(key[8:12],"little");torch.manual_seed(seed2);m.opponent.generator.manual_seed(seed2)
        done,reward=m.step(act)
        while not done:done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
        y.append((1+reward)/2)
    league.v1.save(dest,dict(index=i,rep=j,route=route,draw=draw,digest=b["digest"],orders=b["orders"],scores=y))


def pool(func,tasks,jobs):
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as workers:
        rng=np.random.default_rng(79207954)
        futures=[workers.submit(func,tasks[i]) for i in rng.permutation(len(tasks))]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%32==0 or n==len(tasks):print(n,"/",len(tasks),flush=True)


def run(stage,jobs):
    RUN.mkdir(parents=True,exist_ok=True);cases=fixtures()
    refs=[Path(__file__),OUT/"protocol.md",Path(cross.__file__),Path(search.__file__),Path(challenger.__file__),
          *[cross.incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS],
          *[challenger.OUT/f"actor-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(fixtures=cases,files={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    if stage=="roots":
        pool(collect,[(r,j) for r in cases for j in (0,1) if not root_path(r["index"],j).exists()],jobs)
        table=allocation(cases)
        league.write_locked(OUT/"matrix.json",dict(proposed=len(cases),kept=len(table)//2,slots=table))
        print("matched training slots",len(table),"different mixed prefixes",sum(r["actual"]=="challenger" for r in table),flush=True)
    else:
        table=data.read(OUT/"matrix.json")["slots"]
        with patch.object(data.old.probe,"RUN",RUN):data.old.probe.write_bridge()
        tasks=[(r["index"],r["rep"],k,d) for r in table for k in dict.fromkeys(("incumbent",r["actual"]))
               for d in range(DRAWS) if not end_path(r["index"],r["rep"],k,d).exists()]
        pool(finish,tasks,jobs)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("roots","endings"));ap.add_argument("--jobs",type=int,default=36)
    args=ap.parse_args();run(args.stage,args.jobs)

