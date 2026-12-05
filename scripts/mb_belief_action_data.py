"""Public histories, revealed move labels and roster-locked data for belief-conditioned PPO."""
import argparse
import functools
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import to_id_str

import mb_confident_joint_correction as previous
import resume_mb_actor_pass as recovery

games,actor,data,league,inc=previous.games,previous.actor,previous.data,previous.league,previous.inc
NAME="sketch5-mb-belief-action-ppo"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARMS=("searchterminalppo","beliefactionppo","pairedbeliefactionppo")
GUIDED={a+"guided":a for a in ARMS[1:]}
CLASSES,UNKNOWN=21,21
TARGETS={"NORMAL","ADJACENT_ALLY","ADJACENT_ALLY_OR_SELF","ADJACENT_FOE","ANY"}
UPDATES,GAMES,TEMP=4,64,.08


def roster(view):
    result=[]
    for mon in view.opponent_active_pokemon:
        if mon is None or mon.fainted:
            result.append(None)
        else:
            result.append((to_id_str(mon.name),tuple((k, bool(v.target and v.target.name in TARGETS)) for k,v in list(mon.moves.items())[:4])))
    return result


def slot(identifier):
    ident,_,name=identifier.partition(": ")
    if len(ident)!=3 or ident[:2] not in ("p1","p2") or ident[2] not in "ab":return None
    return ident[:2],"ab".index(ident[2]),to_id_str(name)


def reveal(lines,side,sheet):
    labels=[-1,-1]
    moved=False
    for line in lines:
        w=line.split("|")
        if len(w)<3:continue
        if w[1] in ("turn","upkeep"):break
        if w[1] not in ("move","switch","cant","drag"):continue
        who=slot(w[2])
        if who is None:continue
        role,j,name=who
        rival=role!=side and sheet[j] is not None
        if w[1]=="switch" and rival and not moved and labels[j]<0 and name!=sheet[j][0]:
            labels[j]=0
        if w[1] in ("move","cant"):moved=True
        if w[1]!="move" or not rival or name!=sheet[j][0] or labels[j]>=0 or len(w)<4 or any(v.startswith("[from]") for v in w[5:]):continue
        options=sheet[j][1]
        move=to_id_str(w[3])
        for i,(key,needs_target) in enumerate(options):
            if key!=move:continue
            target=0
            if needs_target:
                t=slot(w[4]) if len(w)>4 else None
                if t is None:break
                target=1+t[1]+2*int(t[0]!=side)
            labels[j]=1+5*i+target
            break
    return labels


def information(match):
    sheet=roster(match.view)
    log=match.battle.log
    turns=[]
    for k in range(len(log)-1,-1,-1):
        if log[k].startswith("|turn|"):
            turns.append(k)
            if len(turns)==4:break
    turns.reverse()
    history=np.full((3,2),UNKNOWN,np.int64)
    for n,(start,end) in enumerate(zip(turns,turns[1:])):
        observed=reveal(log[start+1:end],match.side,sheet)
        history[3-(len(turns)-1)+n]=[x if x>=0 else UNKNOWN for x in observed]
    allowed=np.zeros((2,CLASSES),bool)
    for j,mon in enumerate(sheet):
        allowed[j,0]=True
        if mon:
            for i,(_,use_target) in enumerate(mon[1]):
                off=1+5*i
                if use_target:allowed[j,off+1:off+5]=True
                else:allowed[j,off]=True
    return dict(history=history,allowed=allowed),sheet


def record_after(m,start,sheet,eligible):
    return np.array(reveal(m.battle.log[start:],m.side,sheet) if eligible else [-1,-1],dtype=np.int64)


def namekey(*xs):
    return hashlib.sha256("|".join(map(str,xs)).encode()).digest()


def fresh_matrix(protected):
    blocked=data.fixture_bank()+data.old.pick_fixtures()+data.read(games.OUT/"inputs.json")["matrix"]+data.read(previous.OUT/"inputs.json")["matrix"]
    used={tuple(sorted((r["own"],r["foe"]))) for r in blocked}
    quotas=dict(zip(league.OPPONENTS,(2,2,2,5,5),strict=True))
    cells={(s,o):[] for s in data.SEEDS for o in league.OPPONENTS}
    hashed={league.v1.filehash(data.ROOT/k) for k in protected}
    n=0
    for i in range(400000,650000,8):
        a,b,_,o,s,_,held=previous.fixture(i)
        key=tuple(sorted((a,b)))
        if not held or a==b or key in used or len(cells[s,o])>=quotas[o]:continue
        assert all(t not in protected and league.v1.filehash(data.ROOT/t) not in hashed for t in key)
        cells[s,o].append((i,a,b));used.add(key);n+=1
        if n==64:break
    assert n==64
    result=[]
    for (s,o),fixtures in cells.items():
        for src,a,b in fixtures:
            index=len(result)//2
            for direct,(own,foe) in enumerate(((a,b),(b,a))):
                result.append(dict(index=index,direction=direct,seed=s,op=o,own=own,foe=foe,source=src,
                    sim=1456600000+43*index+direct,seat=("p1","p2")[(index+s+direct)%2]))
    return result


def lock():
    fixtures=data.fixture_bank()
    fit=[r for r in fixtures if not r["validation"]]
    teams={r[k] for r in fit for k in ("own","foe")}
    dev=data.read(league.v1.OUT/"development.json");reserved=data.read(league.v1.OUT/"rosters.json")
    sealed=set(dev["a"]+dev["b"]+reserved["test_a"]+reserved["test_b"])
    held={r[k] for r in fixtures if r["validation"] for k in ("own","foe")}
    blocked={league.v1.filehash(data.ROOT/k) for k in sealed|held}
    assert all(league.v1.filehash(data.ROOT/k) not in blocked for k in teams)
    rounds={}
    for s in data.SEEDS:
        batches=[]
        for u in range(UPDATES):
            batch=[]
            for o,q in zip(league.OPPONENTS,(8,8,8,20,20),strict=True):
                pool=sorted((r for r in fit if r["op"]==o),key=lambda r:namekey("policy",s,u,r["index"]))
                for r in pool[:q]:
                    batch.append(dict(own=r["own"],foe=r["foe"],seat=r["seat"],fixture=r["index"],op=o,seed=s,
                                 sim=1363300000+(s-2)*10000+u*100+len(batch)))
            assert len(batch)==GAMES
            batches.append(batch)
        rounds[str(s)]=batches
    paths=[Path(__file__),OUT/"protocol.md",actor.OUT/"inputs.json",league.OUT/"weights.json",
           *[inc.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(forecast_fixtures=fixtures,training_teams=sorted(teams),rounds=rounds,
             matrix=fresh_matrix(teams|sealed),hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths}))


@functools.lru_cache(maxsize=1)
def inputs():
    return data.read(OUT/"inputs.json")


def example_path(r):return RUN/"teacher"/f"{r['index']}.pkl.gz"


@torch.no_grad()
def collect(r):
    dest=example_path(r)
    if dest.exists():return
    s,own,foe=r["seed"],r["own"],r["foe"]
    ref=data.read(inc.trial_path("modalreply",r,0)) if r["validation"] else None
    sim=ref["sim"] if ref else 1446200000+r["index"]*19
    m=data.Match();league.league_opponent(m,r["op"],own,foe)
    choose=inc.policy(s,own,foe,"modalreply")
    m.reset(own,foe,sim,r["seat"],preview="native")
    torch.manual_seed(sim+700000000)
    rows=[]
    while True:
        raw=m.obs();info,sheet=information(m);start=len(m.battle.log)
        eligible=bool(not any(m.view.force_switch) and m.battle.needs_action(m.foe))
        move=choose(m,m.view,data.batch_obs(raw))
        done,reward=m.step(move)
        y=record_after(m,start,sheet,eligible)
        assert all(x<0 or info["allowed"][j,x] for j,x in enumerate(y))
        if (y>=0).any():
            rows.append(dict(**info,obs=raw["observation"].copy(),y=y))
        if done:break
    if ref:assert (reward,m.lineup,m.opponent.lineup,m.battle.turn)==(ref["reward"],ref["lineup"],ref["opp_lineup"],ref["turns"])
    data.save_gzip(dest,dict(**r,sim=sim,lineup=m.lineup,opp_lineup=m.opponent.lineup,reward=reward,rows=rows))


def pool(fn,tasks,jobs):
    with patch.object(actor,"init",recovery.init):
        actor.pool(fn,tasks,jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","teacher","audit"));p.add_argument("--jobs",type=int,default=30)
    args=p.parse_args();data.init()
    if args.stage=="lock":lock()
    elif args.stage=="teacher":
        tasks=[r for r in inputs()["forecast_fixtures"] if not example_path(r).exists()]
        pool(collect,tasks,args.jobs)
    else:
        results=[]
        for r in inputs()["forecast_fixtures"]:
            path=example_path(r);g=data.load_gzip(path)
            assert all(r[k]==g[k] for k in r)
            y=np.asarray([row["y"] for row in g["rows"]]).reshape(-1,2)
            results.append(dict(**r,sim=g["sim"],lineup=g["lineup"],opp_lineup=g["opp_lineup"],rows=len(y),
                                both=int(np.all(y>=0,axis=1).sum()),sha256=league.v1.filehash(path)))
        league.write_locked(OUT/"public-examples.json",results)
        print("public labelled positions",sum(g["rows"] for g in results),flush=True)

