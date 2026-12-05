"""Collect matched returns for final joint commands on ordinary and partner-sensitive turns."""
import argparse
import hashlib
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_search_aware_proposals as prior
from vgc_posttrain import players

old, original, data, league = prior.study, prior.original, prior.data, prior.league
actor, ei = original.fit.actor, original.ei
NAME = "sketch5-mb-competitive-final-ppo"
RUN, OUT = data.ROOT/"runs"/NAME, data.ROOT/"results"/NAME
PARENT, UNIFORM, TARGETED = old.FREE, "uniformfinalppo", "targetedfinalppo"
CHAMPIONS = league.OPPONENTS[-2:]
DEPTH = np.array(ei.CONFIGS[ei.MODE][2])
CUSTOM, BACKUP = original.custom, ei.backed_up_values


def digest(*parts):
    return hashlib.sha256("|".join(map(str, ("competitive-final",*parts))).encode()).digest()


def lock():
    bank = data.fixture_bank()
    train = sorted(old.exp.inputs()["training_teams"])
    held = sorted({r[k] for r in bank if r["validation"] for k in ("own","foe")})
    dev = data.read(league.v1.OUT/"development.json")
    reserve = data.read(league.v1.OUT/"rosters.json")
    pools = [train, held, dev["a"]+dev["b"]+reserve["test_a"]+reserve["test_b"]]
    hashes = [{league.v1.filehash(data.ROOT/t) for t in pool} for pool in pools]
    assert all(hashes[i].isdisjoint(hashes[j]) for i,j in ((0,1),(0,2),(1,2)))
    groups = [bank, old.base.matrix(), old.matrix(), prior.fresh_matrix(), data.read(prior.risk.OUT/"inputs.json")["matrix"],
              data.read(old.base.labels.OUT/"inputs.json")["matrix"], old.exp.inputs()["matrix"],
              data.read(old.exp.games.OUT/"inputs.json")["matrix"],data.read(old.exp.previous.OUT/"inputs.json")["matrix"],
              data.read(old.base.labels.games.study.OUT/"inputs.json")["matrix"],data.old.pick_fixtures()]
    used = {tuple(sorted((r["own"],r["foe"]))) for g in groups for r in g}
    rng=np.random.default_rng(500012731)
    def new_pair(pool):
        while True:
            a,b=rng.choice(pool,2,replace=False).tolist()
            pair=tuple(sorted((a,b)))
            if pair not in used:
                used.add(pair)
                return a,b
    cases=[]
    for val,limit in ((False,26),(True,10)):
        for rep in range(limit):
            for seed in data.SEEDS:
                for j,op in enumerate(CHAMPIONS):
                    a,b=new_pair(held if val else train)
                    i=len(cases)
                    cases.append(dict(index=i,own=a,foe=b,seed=seed,op=op,validation=val,rep=rep,
                                      seat=("p1","p2")[(rep+seed+j)%2],sim=1537040000+43*i))
    matrix=[]
    template=data.read(prior.OUT/"inputs.json")["matrix"]
    for i in range(len(template)//2):
        a,b=new_pair(held)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(template[2*i+j],own=own,foe=foe,sim=1524800000+33*i+j))
    with patch.object(data.old.probe,"RUN",RUN):
        bridge=data.old.probe.write_bridge()
    files=[Path(__file__),OUT/"protocol.md",Path(original.__file__),bridge,old.OUT/"control-lock.json",old.OUT/"verified.json",league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json",dict(training_teams=train,validation_teams=held,cases=cases,matrix=matrix,
                        hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))


def reversal(actions, scores, best):
    lookup={tuple(a):v for a,v in zip(actions,scores,strict=True)}
    x,y=actions[best]
    strongest=0.
    for u,v in actions:
        if x==u or y==v or (x,v) not in lookup or (u,y) not in lookup:
            continue
        for p,q in ((lookup[x,y]-lookup[u,y],lookup[x,v]-lookup[u,v]),
                    (lookup[x,y]-lookup[x,v],lookup[u,y]-lookup[u,v])):
            if p*q<0:
                strongest=max(strongest,min(abs(p),abs(q)))
    return strongest


def describe(result,traces):
    if result["ids"] is None or len(result["ids"])<3 or result["worlds"]!=8:
        return None
    ids=result["ids"]
    actions=result["pairs"][ids].numpy()
    values=result["values"]
    order=np.argsort(-values,kind="stable").tolist()
    best=order[0]
    assert actions[best].tolist()==result["action"]
    changes=(actions!=actions[best]).sum(1)
    shortlist=[best]
    for distance in (1,2):
        matches=[k for k in order if changes[k]==distance]
        if matches:
            shortlist.append(matches[0])
    shortlist=list(dict.fromkeys([*shortlist,*order]))[:3]
    q=traces[:,shortlist,:]
    world=q@DEPTH
    mean=world.mean(0)
    np.testing.assert_allclose(mean,values[shortlist],atol=1e-8,rtol=0)
    gain=float(world.max(1).mean()-mean[0])
    flips=float(reversal(actions,values,best))
    features=np.column_stack([q.mean(0),mean,world.std(0),np.sort(world,axis=0)[:2].mean(0),
                  np.sort(world,axis=0)[-2:].mean(0),result["gap"][shortlist],
                  changes[shortlist]/2.,(world>=world.max(1,keepdims=True)-1e-9).mean(0)])
    return dict(actions=actions[shortlist].tolist(), win=mean.tolist(), public=features.astype(np.float32),
                reversal=flips,world_gain=gain)


def inspect_plan(args):
    packet={}
    def backed(worlds,beta,depth):
        trace=np.stack([BACKUP([w],beta,depth) for w in worlds])
        packet["trace"]=trace
        return trace.mean(0)
    with patch.object(ei,"backed_up_values",backed):
        result=CUSTOM(*args)
    return result,describe(result,packet.get("trace"))


def rootfile(i):
    return RUN/"roots"/f"{i}.pkl.gz"


@torch.no_grad()
def collect(row):
    i,seed=row["index"],row["seed"]
    if rootfile(i).exists():
        return
    m=data.Match()
    league.league_opponent(m,row["op"],row["own"],row["foe"])
    ref=original.policy(seed,PARENT,row["own"],row["foe"],{})
    m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
    torch.manual_seed(row["sim"]+700000000)
    kept={}
    ranks={}
    eligible=0
    for request in range(600):
        obs=m.obs()
        def observe(*args):
            nonlocal eligible
            result,info=inspect_plan(args)
            if info is None:
                return result
            eligible+=1
            key=digest("pick",i,request)
            priority=(info["reversal"]>.005,info["reversal"],info["world_gain"],key)
            pick=[k for k,r in (("uniform",(key,)),("targeted",priority)) if k not in ranks or r>ranks[k]]
            if pick:
                orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in info["actions"]]
                board=dict(**info,orders=orders,request=request,turn=m.battle.turn,digest=data.old.digest(obs),
                     prefix=m.battle.input_log[2:].copy(),frames={s:actor.frame(s,obs,m.view,only=info["actions"]) for s in data.SEEDS})
                for k in pick:
                    kept[k]=board
                    ranks[k]=(key,) if k=="uniform" else priority
            return result
        with patch.object(original,"custom",observe):
            action=ref(m,m.view,data.batch_obs(obs))
        done,reward=m.step(action)
        if done:
            break
    assert done
    data.save_gzip(rootfile(i),dict(**row,lineup=m.lineup,opp_lineup=m.opponent.lineup,eligible=eligible,kept=kept))


def roots(jobs):
    cases=data.read(OUT/"inputs.json")["cases"]
    chosen=[]
    for val,quota in ((False,20),(True,6)):
        groups={(s,op):[] for s in data.SEEDS for op in CHAMPIONS}
        for rep in (0,quota):
            todo=[r for r in cases if r["validation"]==val and (r["rep"]<quota if not rep else r["rep"]>=quota)
                  and len(groups[r["seed"],r["op"]])<quota]
            old.exp.pool(collect,[r for r in todo if not rootfile(r["index"]).exists()],jobs)
            for r in todo:
                group=groups[r["seed"],r["op"]]
                if len(group)>=quota:
                    continue
                stored=data.load_gzip(rootfile(r["index"]))
                if stored["kept"]:
                    meta={k:v for k,v in stored.items() if k!="kept"}
                    meta["picks"]={k:{a:b[a] for a in ("request","turn","actions","orders","digest","win","reversal","world_gain")}
                                   for k,b in stored["kept"].items()}
                    group.append(meta)
            if all(len(v)==quota for v in groups.values()):
                break
        assert all(len(v)==quota for v in groups.values())
        chosen.extend(r for v in groups.values() for r in v)
    league.write_locked(OUT/"boards.json",chosen)
    print("matchups",len(chosen),"distinct boards",sum(len({p["request"] for p in r["picks"].values()}) for r in chosen),flush=True)


def end_path(i,request,d):
    return RUN/"terminal"/f"{i}-{request}-{d}.json"


def ending_task(task):
    row,kind,draw=task
    i=row["index"]
    b=data.load_gzip(rootfile(i))["kept"][kind]
    out=end_path(i,b["request"],draw)
    if out.exists():
        return
    with patch.object(data.old.probe,"RUN",RUN):
        m=data.old.probe.branch_match()
    m.opponent=players()[1]
    league.league_opponent(m,row["op"],row["own"],row["foe"])
    ref=original.policy(row["seed"],PARENT,row["own"],row["foe"],{})
    key=digest("terminal",i,b["request"],draw)
    scores=[]
    for action in b["actions"]:
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        for step in b["prefix"]:
            m.battle.step(step["choices"])
        assert m.battle.turn==b["turn"] and data.old.digest(m.obs())==b["digest"]
        m.requests=len(b["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        rng=int.from_bytes(key[8:12],"little")
        torch.manual_seed(rng)
        m.opponent.generator.manual_seed(rng)
        done,reward=m.step(action)
        while not done:
            done,reward=m.step(ref(m,m.view,data.batch_obs(m.obs())))
        scores.append((1+reward)/2)
    league.write_locked(out,dict(index=i,request=b["request"],digest=b["digest"],draw=draw,scores=scores))


def endings(jobs):
    roots=data.read(OUT/"boards.json")
    cases={}
    for r in roots:
        for k,v in r["picks"].items():
            for d in range(6 if r["validation"] else 4):
                cases[r["index"],v["request"],d]=(r,k,d)
    order=np.random.default_rng(671209).permutation(len(cases))
    pending=[v for key,v in cases.items() if not end_path(*key).exists()]
    rng=np.random.default_rng(671209)
    old.exp.pool(ending_task,[pending[j] for j in rng.permutation(len(pending))],jobs)
    rows=[]
    for i,t,d in cases:
        packet=data.read(end_path(i,t,d))
        assert (i,t,d)==tuple(packet[k] for k in ("index","request","draw"))
        r,k,_=cases[i,t,d]
        assert packet["digest"]==r["picks"][k]["digest"] and len(packet["scores"])==3 and set(packet["scores"])<={0,.5,1}
        rows.append(packet)
    league.write_locked(OUT/"returns.json",dict(rows=rows,actual_battles=len(rows)*3))
    print("terminal games",len(rows)*3,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","roots","end"))
    p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args()
    data.init()
    if a.stage=="lock":lock()
    elif a.stage=="roots":roots(a.jobs)
    else:endings(a.jobs)

