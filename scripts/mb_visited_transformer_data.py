"""Collect matched terminal supervision at real searched and sampled transformer decisions."""
import argparse
import functools
import gzip
import hashlib
import json
import multiprocessing
import os
import pickle
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_command_coverage as coverage
import mb_joint_search_value as search_value
import measure_mb_continuation_credit as probe
from vgc_posttrain import Match,batch_obs,players

league=probe.league
NAME="sketch5-mb-visited-transformer"
OUT=league.ROOT/"results"/NAME
RUN=league.ROOT/"runs"/NAME
PATHS=("sampled","searched")
DRAWS=4
COUNTS=(22,22,22,63,63)
SEEDS=tuple(league.SEEDS)


def read(path):
    return json.loads(path.read_text())


def dump(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(temp,"wb",compresslevel=1) as stream:pickle.dump(record,stream,protocol=5)
    temp.replace(path)


def pick_fixtures():
    rng=np.random.default_rng(792071)
    source=read(coverage.OUT/"data.json")["matrix"]
    fit=[]
    for opponent,count in zip(league.OPPONENTS,COUNTS,strict=True):
        group=[r for r in source if r["op"]==opponent and not r["validation"]]
        fit.extend(group[i] for i in rng.permutation(len(group))[:count])
    validation=[r for r in source if r["validation"]]
    assert (len(fit),len(validation))==(192,40)
    def rosters(rows):return {r[k] for r in rows for k in ("own","foe")}
    assert rosters(fit).isdisjoint(rosters(validation))
    rows=fit+validation
    assert len({tuple(sorted((r["own"],r["foe"]))) for r in rows})==len(rows)
    return rows


@functools.lru_cache(maxsize=16)
def load_root(i):
    with gzip.open(RUN/"roots"/f"{i}.pkl.gz","rb") as stream:return pickle.load(stream)


def digest(raw):
    return hashlib.sha256(raw["observation"].tobytes()+raw["action_mask"].tobytes()).hexdigest()


def snapshot(match,play,request):
    result={}
    def capture(*args):
        out,data=search_value.capture(*args)
        if data is not None:result.update(data)
        return out
    raw=match.obs()
    with patch.object(league,"plan",capture):actual=play(match,match.view,batch_obs(raw))
    if not result:return actual,None
    pairs=np.asarray(result["actions"],np.int16)
    if len(pairs)<2:return actual,None
    assert list(actual)==result["actions"][np.argmax(result["base"])]
    phi=probe.expert.mechanics(match.view,torch.tensor(pairs)).astype(np.float32)
    return actual,dict(raw={k:v.copy() for k,v in raw.items()},actions=pairs,features=result["features"].astype(np.float32),
        base=result["base"],phi=phi,request=request,digest=digest(raw),prefix=match.battle.input_log[2:].copy(),
        orders=[probe.expert.text_choice(match.view,p.tolist()).removeprefix("/choose ") for p in pairs],
        turn=match.battle.turn)


def before_step(match,seed,sim,request_limit,route,play,allowed):
    states={}
    generator=torch.Generator().manual_seed(sim+1020)
    torch.manual_seed(sim+700_000_000)
    for k in range(request_limit+1):
        if route=="searched" or k in allowed:
            picked,possible=snapshot(match,play,k)
            if possible is not None:states[k]=possible
        if k==request_limit:break
        if route=="sampled":
            choices,scores=probe.expert.prior_scores(probe.expert.policy(seed,2),batch_obs(match.obs()),match.view,seed)
            n=torch.multinomial(torch.from_numpy(scores/1.5).softmax(0),1,generator=generator)
            picked=choices[int(n)].tolist()
        if match.step(picked)[0]:break
    return states


@torch.no_grad()
def roots(r):
    i,j=r["spec"]
    dest=RUN/"roots"/f"{i}.pkl.gz"
    if dest.exists():return
    own,foe,seat,op,seed,sim,val=probe.data.fixture(i)
    g=probe.read(i)
    archived=g["rows"][j]
    request=archived["request"]
    play=league.battle_policy("heuristic",seed,own,foe,"candidate")
    m=Match()
    league.league_opponent(m,op,own,foe)
    observed={}
    for route in reversed(PATHS):
        m.reset(own,foe,sim,seat,preview="native")
        assert (m.lineup,m.opponent.lineup)==(g["lineup"],g["opp_lineup"])
        observed[route]=before_step(m,seed,sim,request,route,play,observed.get("searched",{}))
    common=observed["sampled"].keys()&observed["searched"].keys()
    if not common:raise ValueError(f"No common searchable root for fixture {i}")
    def width(k):return min(len(observed[path][k]["actions"]) for path in PATHS)
    k=max(common,key=lambda k:(width(k),k))
    n=width(k)
    paths={path:observed[path][k] for path in PATHS}
    for root in paths.values():
        if len(root["actions"])!=n:
            ids=np.argsort(-root["base"],kind="stable")[:n]
            for key in ("actions","features","base","phi"):root[key]=root[key][ids]
            root["orders"]=[root["orders"][i] for i in ids]
    sampled=paths["sampled"]
    known={}
    if k==request:
        np.testing.assert_array_equal(sampled["raw"]["observation"],archived["obs"])
        old=read(coverage.RUN/"branches"/f"{i}-{j}.json")
        assert (old["sim"],old["turn"],old["request"],old["lineups"])==(sim,sampled["turn"],k,[m.lineup,m.opponent.lineup])
        assert old["orders"]==archived["orders"]
        for name,labels in zip(old["orders"],zip(*old["deployed"]),strict=True):
            assert len(labels)==DRAWS
            known[name]=list(labels)
    same=(sampled["prefix"]==paths["searched"]["prefix"] and sampled["digest"]==paths["searched"]["digest"])
    if same:
        assert sampled["orders"]==paths["searched"]["orders"]
        np.testing.assert_allclose(sampled["base"],paths["searched"]["base"],atol=1e-9)
    record=dict(index=i,root=j,source_request=request,request=k,width=n,same=same,seed=seed,sim=sim,seat=seat,op=op,
                own=g["own"],foe=g["foe"],lineup=m.lineup,opp_lineup=m.opponent.lineup,validation=val,known=known,paths=paths)
    dump(dest,record)


def ending_path(i,route,draw,col):
    return RUN/"terminal"/str(i)/f"{route}-{draw}-{col}.json"


def label_source(r,route,col):
    if route=="searched" and r["same"]:route="sampled"
    name=r["paths"][route]["orders"][col]
    return (route,r["known"].get(name) if route=="sampled" else None)


@torch.no_grad()
def simulate(task):
    i,route,draw,cols=task
    r=load_root(i)
    todo=[col for col in cols if not ending_path(i,route,draw,col).exists()]
    if not todo:return
    own,foe,seat,op,seed,sim,_=probe.data.fixture(i)
    play=league.battle_policy("heuristic",seed,own,foe,"candidate")
    with patch.object(probe,"RUN",RUN):m=probe.branch_match()
    m.opponent=players()[1]
    league.league_opponent(m,op,own,foe)
    board=r["paths"][route]
    key=hashlib.sha256(f"deployed-credit-{sim}-{r['request']}-{draw}".encode()).digest()
    for col in todo:
        actual,old=label_source(r,route,col)
        assert actual==route and old is None
        m.reset(own,foe,sim,seat,preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for step in board["prefix"]:m.battle.step(step["choices"])
        assert m.battle.turn==board["turn"] and digest(m.obs())==board["digest"]
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        m.opponent.generator.manual_seed(sim+2250031+draw*153321)
        done,reward=m.step(board["actions"][col].tolist())
        while not done:done,reward=m.step(play(m,m.view,batch_obs(m.obs())))
        league.v1.save(ending_path(i,route,draw,col),dict(index=i,route=route,draw=draw,col=col,
            digest=board["digest"],order=board["orders"][col],score=(reward+1)/2,turns=m.battle.turn))


def ending(r,route,draw,col):
    key,known=label_source(r,route,col)
    if known is not None:return known[draw]
    x=read(ending_path(r["index"],key,draw,col))
    assert (x["digest"],x["order"],x["draw"])==(r["paths"][route]["digest"],r["paths"][route]["orders"][col],draw)
    assert x["score"] in (0,.5,1)
    return x["score"]


def tasks(fixture,needed):
    r=load_root(fixture["spec"][0])
    groups=[]
    for route in PATHS:
        if route=="searched" and r["same"]:continue
        cols=[c for c in range(r["width"]) if label_source(r,route,c)[1] is None]
        for draw in range(DRAWS):
            todo=[c for c in cols if not needed or not ending_path(r["index"],route,draw,c).exists()]
            groups.extend((r["index"],route,draw,todo[j:j+4]) for j in range(0,len(todo),4))
    return groups


def report(fixtures):
    rows=[]
    total=new=archived=shared=0
    for f in fixtures:
        r=load_root(f["spec"][0])
        clean={k:v for k,v in r.items() if k not in ("known","paths")}
        for route in PATHS:
            p=r["paths"][route]
            y=[[ending(r,route,d,c) for c in range(r["width"])] for d in range(DRAWS)]
            clean[route]=dict(turn=p["turn"],orders=p["orders"],digest=p["digest"],outcomes=y)
        rows.append(clean)
        count=2*r["width"]*DRAWS
        total+=count
        ng=sum(len(t[3]) for t in tasks(f,False))
        new+=ng
        matched=r["width"]*DRAWS if r["same"] else 0
        shared+=matched
        archived+=count-ng-matched
    stats=dict(positions=len(fixtures),fit=sum(not x["validation"] for x in rows),validation=sum(x["validation"] for x in rows),
        width_counts=dict(Counter(x["width"] for x in rows)),at_original_request=sum(r["request"]==r["source_request"] for r in rows),
        total=total,new_terminal_games=new,archived=archived,shared_across_paths=shared)
    league.v1.save(OUT/"data.json",dict(**stats,fixtures=rows));print(stats,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("roots","terminal","report"))
    parser.add_argument("--jobs",type=int,default=30)
    args=parser.parse_args()
    probe.init()
    with patch.object(probe,"RUN",RUN):bridge=probe.write_bridge()
    fixtures=pick_fixtures()
    files=(Path(__file__),OUT/"protocol.md",coverage.OUT/"data.json",coverage.OUT/"verified.json",bridge,league.OUT/"protocol.json")
    league.write_locked(OUT/"data-inputs.json",dict(fixtures=fixtures,draws=DRAWS,hashes={str(f.relative_to(league.ROOT)):league.v1.filehash(f) for f in files}))
    if args.stage=="report":return report(fixtures)
    if args.stage=="roots":jobs=fixtures;func=roots
    else:
        jobs=[j for f in fixtures for j in tasks(f,True)]
        rng=np.random.default_rng(157727)
        jobs=[jobs[i] for i in rng.permutation(len(jobs))]
        func=simulate
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=probe.init) as pool:
        for n,_ in enumerate(pool.map(func,jobs),1):
            if n%50==0 or n==len(jobs):print(n,"/",len(jobs),flush=True)
    if args.stage=="terminal":report(fixtures)


if __name__=="__main__":main()

