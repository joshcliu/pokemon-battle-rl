"""Collect terminal rewards for the exact public move pair offered to the deployed chooser."""
import argparse
import hashlib
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_reply_conditioned_actor as previous
from vgc_posttrain import players

old=previous.study
labels,data,league,exp=old.labels,old.data,old.league,old.exp
FROZEN,UPDATED=old.FROZEN,old.FOCUS
NAME="sketch5-mb-public-proposal-returns"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME


def key(*parts):
    return hashlib.sha256("|".join(map(str,("public-pair-iteration",*parts))).encode()).digest()


def schedule():
    fixtures=data.fixture_bank();rows=[]
    for h in (False,True):
        for op in league.OPPONENTS:
            group=sorted((r for r in fixtures if r["validation"]==h and r["op"]==op),key=lambda r:key("opening",r["index"]))
            for i,r in enumerate(group):
                rows.append(dict(**r,forecast=(FROZEN,UPDATED)[i%2],proposed_rollin=bool((i//2)%2)))
    return rows


def matrix():
    old_matrix=data.read(labels.OUT/"inputs.json")["matrix"]
    prohibited={tuple(sorted((r["own"],r["foe"]))) for r in old_matrix+data.fixture_bank()+data.read(labels.games.study.OUT/"inputs.json")["matrix"]+labels.exp.inputs()["matrix"]+data.old.pick_fixtures()+data.read(labels.exp.games.OUT/"inputs.json")["matrix"]+data.read(labels.exp.previous.OUT/"inputs.json")["matrix"]+data.read(labels.games.study.prior.OUT/"inputs.json")["matrix"]}
    held=sorted({r[k] for r in data.fixture_bank() if r["validation"] for k in ("own","foe")})
    train={r[k] for r in data.fixture_bank() if not r["validation"] for k in ("own","foe")}
    dev=data.read(league.v1.OUT/"development.json");reserve=data.read(league.v1.OUT/"rosters.json")
    block=train|set(dev["a"]+dev["b"]+reserve["test_a"]+reserve["test_b"]+exp.inputs()["training_teams"])
    assert {league.v1.filehash(data.ROOT/t) for t in held}.isdisjoint({league.v1.filehash(data.ROOT/t) for t in block})
    rng=np.random.default_rng(81871332);rows=[]
    for s in data.SEEDS:
        for op,count in zip(league.OPPONENTS,(2,2,2,5,5),strict=True):
            for _ in range(count):
                while True:
                    a,b=rng.choice(held,2,replace=False).tolist()
                    pair=tuple(sorted((a,b)))
                    if pair not in prohibited:break
                prohibited.add(pair);i=len(rows)//2
                for direction,(own,foe) in enumerate(((a,b),(b,a))):
                    rows.append(dict(index=i,direction=direction,own=own,foe=foe,op=op,seed=s,
                       seat=("p1","p2")[(s+i+direction)%2],sim=1203100000+57*i+direction))
    assert len(rows)==128
    return rows


def lock():
    with patch.object(data.old.probe,"RUN",RUN):bridge=data.old.probe.write_bridge()
    files=[Path(__file__),OUT/"protocol.md",bridge,old.OUT/"fit-inputs.json",old.OUT/"action-coverage.json",
           labels.OUT/"fit-inputs.json",*[previous.checkpoint(s) for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(candidates=schedule(),matrix=matrix(),hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))


def rootfile(r):return RUN/"roots"/f"{r['index']}.pkl.gz"
def endfile(r,j):return RUN/"end"/f"{r['index']}-{j}.json"


def proposal(record,view,seed,forecast):
    base=np.asarray(record["base"],float);i=int(base.argmax())
    orders=[league.text_choice(view,a).removeprefix("/choose ") for a in record["actions"]]
    world=np.asarray(record["features"],float);x=previous.design(world,orders)
    model=previous.model(seed)
    j=previous.pick(base,x,model["coef"],model["strength"])
    if i==j:return i,j,None
    residual=float((x[j]-x[i])@np.asarray(model["coef"]))
    gap=float(base[i]-base[j]);flags=x[j,-7:]-x[i,-7:]
    features=[gap,base[i]-np.partition(base,-2)[-2],np.ptp(base),base[i],residual,np.clip(model["strength"]*residual,-previous.CAP,previous.CAP)-gap,
              float(forecast==UPDATED),min(view.turn,20)/20,*flags]
    return i,j,dict(x=list(map(float,features)),orders=[orders[i],orders[j]],actions=[record["actions"][i],record["actions"][j]])


@torch.no_grad()
def collect(r):
    if rootfile(r).exists():return
    actor=previous.reply.policy(r["seed"],r["forecast"],r["own"],r["foe"],{})
    for rep in (0,1):
        sim=1223000000+41*r["index"]+rep
        m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],sim,r["seat"],preview="native");torch.manual_seed(sim+700000000)
        best=None;recorded=None;eligible=0
        for t in range(600):
            obs=m.obs()
            def choose(*args):
                nonlocal best,recorded,eligible
                res,rec=labels.games.study.search.capture(*args)
                if rec is None:return res
                i,j,extra=proposal(rec,m.view,r["seed"],r["forecast"])
                assert res["action"]==rec["actions"][i]
                if extra:
                    eligible+=1;rank=key("state",r["index"],rep,t)
                    if best is None or rank<best:
                        best=rank
                        recorded=dict(**extra,request=t,turn=m.battle.turn,prefix=m.battle.input_log[2:].copy(),digest=data.old.digest(obs))
                return dict(res,action=rec["actions"][j if r["proposed_rollin"] else i])
            with patch.object(league,"plan",choose):action=actor(m,m.view,data.batch_obs(obs))
            done,reward=m.step(action)
            if done:break
        assert done
        if recorded is not None or rep==1:break
    data.save_gzip(rootfile(r),dict(**r,sim=sim,rep=rep,lineup=m.lineup,opp_lineup=m.opponent.lineup,eligible=eligible,board=recorded))


def roots(jobs):
    cases=data.read(OUT/"inputs.json")["candidates"]
    # Earlier fixtures have priority. Skip only after their opponent/split quota is filled.
    chosen=[]
    for held,limits in ((False,(15,15,15,41,42)),(True,(4,4,4,10,10))):
        groups={op:[r for r in cases if r["validation"]==held and r["op"]==op] for op in league.OPPONENTS}
        completed={op:[] for op in groups};offset={op:0 for op in groups}
        while True:
            todo=[]
            for op,limit in zip(league.OPPONENTS,limits,strict=True):
                gap=limit-len(completed[op]);part=groups[op][offset[op]:offset[op]+gap] if gap>0 else []
                offset[op]+=len(part);todo.extend(part)
            if not todo:break
            exp.pool(collect,[r for r in todo if not rootfile(r).exists()],jobs)
            for r in todo:
                g=data.load_gzip(rootfile(r))
                if g["board"] is None:continue
                b=g.pop("board")
                completed[r["op"]].append(dict(**g,**{k:v for k,v in b.items() if k!="prefix"}))
        for op in groups:chosen.extend(completed[op])
    assert len({r["index"] for r in chosen})==len(chosen)
    league.write_locked(OUT/"boards.json",chosen)
    print("roots",len(chosen),flush=True)


@torch.no_grad()
def finish(task):
    r,j=task;dest=endfile(r,j)
    if dest.exists():return
    board=data.load_gzip(rootfile(r))["board"]
    actor=previous.reply.policy(r["seed"],r["forecast"],r["own"],r["foe"],{})
    with patch.object(data.old.probe,"RUN",RUN):m=data.old.probe.branch_match()
    m.opponent=players()[1];league.league_opponent(m,r["op"],r["own"],r["foe"])
    seed=key("terminal",r["index"],j);ys=[]
    for action in r["actions"]:
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for step in board["prefix"]:m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==r["digest"] and m.battle.turn==r["turn"]
        m.requests=len(board["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",seed[:8]))))
        s=int.from_bytes(seed[8:12],"little");torch.manual_seed(s);m.opponent.generator.manual_seed(s)
        done,reward=m.step(action)
        while not done:done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
        ys.append((1+reward)/2)
    league.write_locked(dest,dict(index=r["index"],draw=j,digest=r["digest"],scores=ys))


def run(stage,jobs):
    RUN.mkdir(parents=True,exist_ok=True)
    if stage=="lock":return lock()
    if stage=="roots":return roots(jobs)
    rows=data.read(OUT/"boards.json")
    if stage=="smoke":
        for op in league.OPPONENTS:finish((next(r for r in rows if r["op"]==op),0))
        return
    tasks=[(r,d) for r in rows for d in range(6)];exp.pool(finish,[t for t in tasks if not endfile(*t).exists()],jobs)
    result=[]
    for r in rows:
        ds=[data.read(endfile(r,j)) for j in range(6)]
        assert all(d["digest"]==r["digest"] and d["draw"]==j and d["index"]==r["index"] for j,d in enumerate(ds))
        result.append(dict(index=r["index"],draws=[d["scores"] for d in ds]))
    league.write_locked(OUT/"returns.json",dict(rows=result,terminal_games=12*len(rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","roots","smoke","end"));p.add_argument("--jobs",type=int,default=34)
    a=p.parse_args();data.init();run(a.stage,a.jobs)

