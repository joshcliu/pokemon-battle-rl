"""Collect mandatory replacement decisions and their matched end-of-battle outcomes."""
import argparse
import functools
import hashlib
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_joint_payoff as shared
import mb_midgame_plan as mid
from vgc_posttrain import players

data,league,cross=shared.data,shared.league,shared.cross
ei=data.context.ei
NAME="sketch5-mb-replacement-policy"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
DRAWS=4


def fixtures():
    rng=np.random.default_rng(17925347);bank=data.fixture_bank()
    result=[]
    for op,n in zip(league.OPPONENTS,(24,24,24,44,44),strict=True):
        fit=[r for r in bank if not r["validation"] and r["op"]==op]
        result.extend(fit[i] for i in rng.permutation(len(fit))[:n])
    result.extend(r for r in bank if r["validation"])
    assert len(result)==224
    return result


def rootpath(i,j):return RUN/"roots"/f"{i}-{j}.pkl.gz"
def endpath(i,j,d):return RUN/"endings"/f"{i}-{j}-{d}.json"
@functools.lru_cache(maxsize=24)
def root(i,j):return data.load_gzip(rootpath(i,j))


def offers(model,raw,view,seed):
    if not any(view.force_switch):return None
    pairs,logp=ei.distribution(model,raw)
    if len(pairs)<2 or bool((pairs>6).any()):return None
    priors=logp.numpy()+ei.mechanics(view,pairs)@ei.fitted(seed)
    ids=priors.argsort()[::-1][:4].copy()
    return pairs[ids].tolist(),priors[ids]-priors[ids[0]]


def matchup(mon,foes):
    def pressure(a,b):
        return max((mid.matchup_hit(a["species"],m,b["species"],b["ability"]) for m in a["moves"]),default=0.)
    if not mon:return np.zeros(19)
    enemies=[f for f in foes if f]
    hits=[pressure(mon,f) for f in enemies];incoming=[pressure(f,mon) for f in enemies]
    moves=set(mon["moves"]);ability=mon["ability"]
    return np.array([mon["hp"],mon["baseSpeed"]/150,sum(hits),max(hits,default=0),sum(incoming),max(incoming,default=0),
        sum(v>=f["hp"] for v,f in zip(hits,enemies)),sum(v>=mon["hp"] for v in incoming),
        sum(mon["baseSpeed"]>f["baseSpeed"] for f in enemies),bool(mon["status"]),
        "fakeout" in moves,bool(moves&{"followme","ragepowder","allyswitch"}),
        bool(moves&{"tailwind","trickroom"}),bool(moves&{"protect","detect","spikyshield"}),
        ability=="intimidate",ability in ("drought","drizzle","snowwarning","sandstream"),
        "regenerator"==ability,bool(moves&{"spore","yawn","thunderwave"}),bool(moves&{"helpinghand","wideguard","quickguard"})],float)


def features(view,actions):
    pos=mid.projection(view);team=list(view.team.values());lookup={m["name"]:m for m in pos["bench"][0]}
    board=[];tactics=[]
    for pair in actions:
        active=pos["own"].copy();used=[]
        for slot,a in enumerate(pair):
            if a:
                name=team[a-1].name
                if name not in lookup:return None
                active[slot]=lookup[name];used.append(name)
        after={**pos,"own":active,"bench":[[m for m in pos["bench"][0] if m["name"] not in used],pos["bench"][1]]}
        f=mid.features(after)
        left,right=[matchup(m,pos["foe"]) for m in active]
        entry=sum((matchup(lookup[name],pos["foe"]) for name in used),np.zeros_like(left))
        board.append(f);tactics.append(np.concatenate((entry,left+right,left*right)))
    return np.asarray(board),np.asarray(tactics)


@torch.no_grad()
def collect(t):
    r,j=t;i=r["index"];dest=rootpath(i,j)
    if dest.exists():return
    sim=1939240000+i*37+j;s=r["seed"]
    act=cross.incumbent.policy(s,r["own"],r["foe"],"modalreply")
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],sim,r["seat"],preview="native")
    torch.manual_seed(sim+700000000)
    rng=np.random.default_rng([792241,sim]);picked=None;eligible=0;forced=0;ticks=0
    while True:
        request=m.obs();raw=data.batch_obs(request)
        if any(m.view.force_switch):forced+=1
        def plan(*args):
            nonlocal picked,eligible
            result=data.ORIGINAL_PLANNER(*args)
            options=offers(*args[:4])
            if options is None:return result
            actions,prior=options
            assert actions[0]==result["action"] and result["ids"] is None
            f=features(m.view,actions)
            if f is None:return result
            eligible+=1
            if rng.integers(eligible)==0:
                board,tactics=f
                picked=dict(actions=actions,prior=prior,board=board,tactics=tactics,
                    orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in actions],
                    raw=request,prefix=m.battle.input_log[2:].copy(),digest=data.old.digest(request),
                    request=ticks,turn=m.battle.turn)
            return result
        with patch.object(league,"plan",plan):a=act(m,m.view,raw)
        done,reward=m.step(a);ticks+=1
        if done:break
    if picked is not None:
        raw=data.batch_obs(picked.pop("raw"))
        picked["embeddings"]={seed:cross.embedding.semantic(seed,raw,picked["actions"]) for seed in data.SEEDS}
    data.save_gzip(dest,dict(**r,rep=j,sim=sim,lineup=m.lineup,opp_lineup=m.opponent.lineup,eligible=eligible,
             forced=forced,requests=ticks,reward=reward,picked=picked))


@torch.no_grad()
def finish(t):
    i,j,d=t;dest=endpath(*t)
    if dest.exists():return
    r=root(i,j);b=r["picked"];s,own,foe,sim,seat,op=(r[k] for k in ("seed","own","foe","sim","seat","op"))
    actor=cross.incumbent.policy(s,own,foe,"modalreply")
    with patch.object(data.old.probe,"RUN",RUN):m=data.old.probe.branch_match()
    m.opponent=players()[1];league.league_opponent(m,op,own,foe)
    h=hashlib.sha256(f"reserve-{sim}-{d}".encode()).digest();scores=[]
    try:
        for a in b["actions"]:
            m.reset(own,foe,sim,seat,preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for st in b["prefix"]:m.battle.step(st["choices"])
            assert cross.replay.observation(m)==b["digest"] and any(m.view.force_switch)
            m.requests=len(b["prefix"]);m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",h[:8]))))
            n=int.from_bytes(h[8:12],"little");torch.manual_seed(n);m.opponent.generator.manual_seed(n)
            done,reward=m.step(a)
            while not done:done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
            scores.append((1+reward)/2)
    finally:m.battle.close()
    league.write_locked(dest,dict(index=i,rep=j,draw=d,digest=b["digest"],orders=b["orders"],scores=scores))


def run(stage,jobs):
    RUN.mkdir(parents=True,exist_ok=True);cases=fixtures()
    refs=[Path(__file__),OUT/"protocol.md",Path(shared.__file__),Path(mid.__file__),
          *[cross.incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(fixtures=cases,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    tasks=[(r,j) for r in cases for j in range(1 if r["validation"] else 2)]
    if stage=="smoke":
        shared.init();collect(tasks[0]);r=root(tasks[0][0]["index"],0)
        print(r["forced"],r["eligible"],r["picked"] and r["picked"]["orders"],flush=True);return
    if stage=="roots":
        shared.pool(collect,[t for t in tasks if not rootpath(t[0]["index"],t[1]).exists()],jobs)
        rows=[]
        for r,j in tasks:
            g=root(r["index"],j);b=g["picked"]
            rows.append({**{k:v for k,v in g.items() if k!="picked"},"board":{k:b[k] for k in ("orders","digest","turn","request")} if b else None})
        league.write_locked(OUT/"matrix.json",rows)
        print("eligible",sum(bool(r["board"]) for r in rows),"/",len(rows),flush=True);return
    with patch.object(data.old.probe,"RUN",RUN):data.old.probe.write_bridge()
    items=[(r["index"],r["rep"],d) for r in data.read(OUT/"matrix.json") if r["board"] for d in range(DRAWS)]
    shared.pool(finish,[t for t in items if not endpath(*t).exists()],jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("smoke","roots","endings"));p.add_argument("--jobs",type=int,default=18)
    a=p.parse_args();run(a.stage,a.jobs)

