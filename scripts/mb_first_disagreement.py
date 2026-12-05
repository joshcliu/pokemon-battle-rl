"""Collect paired first and randomly selected physical disagreements from complete native games."""
import argparse
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_late_joint_ppo as parent

h,c,m,p,s,data,league=parent.h,parent.c,parent.h.m,parent.h.p,parent.s,parent.data,parent.league
BASE,PPO=h.BASE,h.PHYSICAL
NAME="sketch5-mb-first-disagreement"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME


def lock():
    pools=data.read(s.OUT/"inputs.json")
    train,valid=sorted(pools["training_teams"]),sorted(pools["validation_teams"])
    dev=data.read(league.v1.OUT/"development.json");reserve=data.read(league.v1.OUT/"rosters.json")
    banks=(train,valid,dev["a"]+dev["b"],reserve["test_a"]+reserve["test_b"])
    hashed=[{league.v1.filehash(data.ROOT/f) for f in bank} for bank in banks]
    assert all(not a&b for a,b in combinations(hashed,2))
    cfg=data.read(parent.OUT/"inputs.json");used=set();recent=set()
    for folder in (parent.OUT,h.OUT,c.OUT,c.replication.OUT,m.OUT,p.OUT):
        recent.update(c.pair(r) for r in data.read(folder/"inputs.json")["matrix"])
    old=data.read(c.OUT/"inputs.json")
    recent.update(c.pair(r) for r in old["held"])
    oldtrain={c.pair(r) for r in old["archive"]+old["training"]}
    for f in sorted((data.ROOT/"results").glob("sketch5-mb-*/inputs.json")):
        if f.parent==OUT:continue
        doc=data.read(f)
        if not isinstance(doc,dict):continue
        for key in ("matrix","cases"):
            rows=doc.get(key)
            if isinstance(rows,list):
                used.update((r.get("seed"),r.get("op"),c.pair(r)) for r in rows if isinstance(r,dict) and r.get("own") in valid and r.get("foe") in valid)
    rng=np.random.default_rng(19471351);groups={}
    for key,bank,lo,hi,start in (("training",train,32,80,10000),("held",valid,6,15,20000)):
        avoid=oldtrain if key=="training" else recent
        rows=[]
        for k in data.SEEDS:
            for op in league.OPPONENTS:
                for rep in range(hi if op in league.OLD else lo):
                    for _ in range(5000):
                        own,foe=rng.choice(bank,2,replace=False).tolist();pair=tuple(sorted((own,foe)))
                        if pair not in avoid and (k,op,pair) not in used:break
                    else:raise ValueError("sampling exhausted")
                    avoid.add(pair);i=start+len(rows)
                    rows.append(dict(index=i,seed=k,op=op,own=own,foe=foe,sim=2070120000+31*i,seat=("p1","p2")[(k+rep)%2]))
        groups[key]=rows
    available=sorted(set(combinations(valid,2))-recent);taken=set();matrix=[]
    for i in range(128):
        a,b=cfg["matrix"][2*i:2*i+2]
        choices=[pair for pair in available if pair not in taken and (a["seed"],a["op"],pair) not in used]
        pair=choices[rng.integers(len(choices))];taken.add(pair);own,foe=pair if rng.integers(2) else pair[::-1]
        for d,r in enumerate((a,b)):matrix.append(dict(r,own=(own,foe)[d],foe=(foe,own)[d],sim=2072010000+47*i+d))
    assert len(groups["training"])==1024 and len(groups["held"])==192 and len(taken)==128
    refs=[Path(__file__),OUT/"protocol.md",h.OUT/(PPO+".json"),parent.OUT/"pooled-replays.json",league.OUT/"weights.json",
          *[data.ROOT/"scripts"/(name+".py") for name in ("train_mb_first_disagreement","eval_mb_first_disagreement")]]
    league.write_locked(OUT/"inputs.json",dict(**groups,matrix=matrix,hashes=h.j.manifest(refs)))


def recordpath(i):return RUN/"rollins"/f"{i}.pkl.gz"


def endpoint(i,t,d):return RUN/"endings"/f"{i}-{t}-{d}.json"


class Player:
    def __init__(self,seed,own,foe,audit):
        self.base=p.previous.Player(seed,own,foe,BASE,audit)
        self.ap,self.bc=h.head(PPO)
        self.audit=audit

    def menu(self,match,view,raw,route):
        observed={}
        options=p.pilot.old.options
        def select(*args):
            offers,x=options(*args)
            j=int((p.pilot.old.LOG_PRIOR+x@self.ap).argmax())
            diff=x[j]-x[0]
            hp=lambda side:sum(a.current_hp_fraction for a in side if a is not None)/2
            turn=min(view.turn,12)/6-1
            u=np.r_[diff,1.,turn,hp(view.active_pokemon)-hp(view.opponent_active_pokemon),
                    (sum(a.fainted for a in view.opponent_team.values())-sum(a.fainted for a in view.team.values()))/4].astype(np.float32)
            use=bool(j and route(u))
            observed.update(proposal=u,alt=j,used=use)
            return ([offers[j],*offers[1:]] if use else offers),x
        with patch.object(p.pilot.old,"options",select):
            fallback,packet=m.observe(self.base,match,view,raw)
        alt=fallback
        x=np.zeros(233,np.float32)
        if packet is not None and np.count_nonzero(packet["prior"])>1:
            values=np.column_stack((packet["features"],c.contextual(raw,view,packet["actions"])))
            idx=h.choice(values,packet["prior"],self.bc);alt=packet["actions"][idx]
            if alt!=fallback:x=values[idx].copy()
        if not observed:
            observed=dict(proposal=None,alt=0,used=False)
        return dict(**observed,actions=[fallback,alt],x=x)

    def routes(self,match,view,raw):
        # A shadow plan can inspect the exact same RNG state without consuming the live battle stream.
        state=torch.get_rng_state()
        first=self.menu(match,view,raw,lambda _:False)
        other=first
        if first["alt"]:
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(state)
                other=self.menu(match,view,raw,lambda _:True)
            np.testing.assert_allclose(first["proposal"],other["proposal"],rtol=0,atol=0)
        return first,other


def transcript(match):
    return hashlib.sha256(json.dumps(match.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()


def parity(row):
    for arm in (BASE,PPO):
        match=data.Match(independent=True)
        try:
            league.league_opponent(match,row["op"],row["own"],row["foe"])
            player=Player(row["seed"],row["own"],row["foe"],{})
            match.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
            torch.manual_seed(row["sim"]+700000000)
            while True:
                left,right=player.routes(match,match.view,data.batch_obs(match.obs()))
                done,reward=match.step(left["actions"][0] if arm==BASE else right["actions"][1])
                if done:break
            original=data.read(parent.path(row,arm))
            assert (match.lineup,match.opponent.lineup,transcript(match),(reward+1)/2)==(original["lineup"],original["opp_lineup"],original["digest"],original["score"])
            league.write_locked(RUN/"parity"/f"{row['index']}-{row['direction']}-{arm}.json",dict(digest=original["digest"],seed=row["seed"],op=row["op"]))
        finally:match.battle.close()


def verify(jobs):
    fixtures=data.read(parent.OUT/"inputs.json")["matrix"]
    rows=[next(r for r in fixtures if r["seed"]==k and r["op"]==op) for k in data.SEEDS for op in league.OPPONENTS]
    s.old.exp.pool(parity,rows,jobs)
    dst=[data.read(RUN/"parity"/f"{r['index']}-{r['direction']}-{a}.json") for r in rows for a in (BASE,PPO)]
    league.write_locked(OUT/"parity.json",dst)


def play(row):
    match=data.Match(independent=True)
    try:
        league.league_opponent(match,row["op"],row["own"],row["foe"])
        player=Player(row["seed"],row["own"],row["foe"],{})
        match.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        torch.manual_seed(row["sim"]+700000000)
        first=None;uniform=None;best=b"";count=0;frame=0
        while True:
            obs=match.obs()
            a,b=player.routes(match,match.view,data.batch_obs(obs))
            if a["actions"][0]!=b["actions"][1]:
                count+=1
                key=s.digest("first-uniform-disagreement",row["index"],frame)
                if first is None or key>best:
                    assert a["proposal"] is not None
                    record=dict(frame=frame,turn=match.battle.turn,digest=data.old.digest(obs),
                        prefix=match.battle.input_log[2:].copy(),actions=[a["actions"],b["actions"]],
                        proposer=a["proposal"],offer_changed=bool(a["alt"]),chooser=np.stack([a["x"],b["x"]]))
                    if first is None:first=record
                    if key>best:best=key;uniform=record
            done,y=match.step(a["actions"][0])
            if done:break
            frame+=1
        r=dict(row,lineup=match.lineup,opp_lineup=match.opponent.lineup)
        data.save_gzip(recordpath(row["index"]),dict(row=r,first=first,uniform=uniform,count=count,score=(1+y)/2,digest=transcript(match)))
    finally:match.battle.close()


@lru_cache(maxsize=40)
def rollout(i):return data.load_gzip(recordpath(i))


def capture(kind,jobs):
    rows=data.read(OUT/"inputs.json")[kind]
    s.old.exp.pool(play,[r for r in rows if not recordpath(r["index"]).exists()],jobs)
    inventory=[]
    for r in rows:
        g=rollout(r["index"])
        assert all(g["row"][k]==v for k,v in r.items())
        inventory.append(dict(g["row"],disagreements=g["count"],frames=[g[t]["frame"] if g[t] else None for t in ("first","uniform")]))
    league.write_locked(OUT/(kind+"-rollins.json"),inventory)


def boards(i):
    g=rollout(i)
    return {g[t]["frame"]:g[t] for t in ("first","uniform") if g[t] is not None}


def drawcount(b):
    count=len({tuple(a) for menu in b["actions"] for a in menu})
    assert count in (2,3,4)
    return 12//count


def draw(job):
    row,frame,d=job;i=row["index"];b=boards(i)[frame]
    with (patch.object(p,"source_board",lambda key:b),patch.object(p,"drawpath",lambda key,draw:endpoint(key,frame,draw)),
          patch.object(p.pilot.old,"Player",m.Incumbent)):
        p.run_draw((row,d))


def endings(kind,jobs):
    rows=data.read(OUT/(kind+"-rollins.json"))
    tasks=[(r,t,d) for r in rows for t,b in boards(r["index"]).items() for d in range(140,140+drawcount(b))]
    todo=[v for v in tasks if not endpoint(v[0]["index"],v[1],v[2]).exists()];rng=np.random.default_rng(985513)
    s.old.exp.pool(draw,[todo[i] for i in rng.permutation(len(todo))],jobs)
    total=0
    for r,frame,d in tasks:
        b=boards(r["index"])[frame];record=data.read(endpoint(r["index"],frame,d))
        assert (record["index"],record["draw"],record["digest"])==(r["index"],d,b["digest"])
        physical={}
        for orders,values in zip(b["actions"],record["scores"],strict=True):
            for order,v in zip(orders,values,strict=True):
                assert v in (0,.5,1) and physical.setdefault(tuple(order),v)==v
        assert len(physical)==record["games"];total+=len(physical)
    eligible=sum(r["disagreements"]>0 for r in rows);different=sum(r["frames"][0]!=r["frames"][1] for r in rows)
    assert total==12*(eligible+different)
    league.write_locked(OUT/(kind+"-counts.json"),dict(games=len(rows),eligible=eligible,different_positions=different,nominal_per_sampler=12*eligible,native_endings=total))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("lock","parity","training","held","training-ends","held-ends"));ap.add_argument("--jobs",type=int,default=48)
    args=ap.parse_args();data.init()
    if args.stage=="lock":lock()
    elif args.stage=="parity":verify(args.jobs)
    elif args.stage.endswith("-ends"):endings(args.stage.split("-")[0],args.jobs)
    else:capture(args.stage,args.jobs)

