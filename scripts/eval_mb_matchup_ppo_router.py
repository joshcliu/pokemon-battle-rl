"""Test whether a learned opening route outperforms both constant planners on complete games."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_competitive_final_ppo as panel
import train_mb_matchup_ppo_router as fit

s,data,league,OUT,RUN=fit.s,fit.data,fit.league,fit.OUT,fit.RUN
ARMS=(s.OLD,s.NEW,*fit.ARMS)


def policy(seed,arm,own,foe,audit):
    # Build both services before the live match reset; the public-fixture constructor uses a simulator.
    frozen=[s.s.original.policy(seed,k,own,foe,audit) for k in ARMS[:2]]
    chosen=None
    @torch.no_grad()
    def play(match,view,raw):
        nonlocal chosen
        if chosen is None:
            x=s.features(seed,view,raw)
            chosen=fit.route(seed,arm,x)
            audit["route"]=chosen
        return frozen[chosen](match,view,raw)
    return play


def reference(r):
    old=data.read(s.path(r,s.OLD,"selection"))
    new=data.read(panel.path(r,s.NEW))
    assert all(old[k]==new[k] for k in (*r,"lineup","opp_lineup"))
    return old,new


def parity():
    matrix=data.read(OUT/"inputs.json")["matrix"]
    cases=[]
    for arm in fit.ARMS:
        for op in league.OPPONENTS:
            reps=[r for r in matrix if r["op"]==op]
            used=set()
            for r in reps:
                a,b=reference(r)
                route=fit.route(r["seed"],arm,a["audit"]["context"])
                if route in used:continue
                used.add(route)
                audit={}
                choose=policy(r["seed"],arm,r["own"],r["foe"],audit)
                m=data.Match()
                league.league_opponent(m,op,r["own"],r["foe"])
                m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
                torch.manual_seed(r["sim"]+700000000)
                while True:
                    done,reward=m.step(choose(m,m.view,data.batch_obs(m.obs())))
                    if done:break
                digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
                ref=(a,b)[route]
                assert audit["route"]==route and digest==ref["digest"] and (1+reward)/2==ref["score"]
                cases.append(dict(arm=arm,op=op,seed=r["seed"],route=route,index=r["index"],direction=r["direction"],digest=digest))
                if len(used)==2:break
    league.write_locked(OUT/"parity.json",cases)


def select():
    parity()
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        old,new=reference(r)
        routes=[fit.route(r["seed"],a,old["audit"]["context"]) for a in fit.ARMS]
        z=[old["score"],new["score"]]
        rows.append(dict(**r,lineup=old["lineup"],opp_lineup=old["opp_lineup"],routes=routes,
                    scores=[*z,*[z[j] for j in routes]],digests=[old["digest"],new["digest"]]))
    pt=np.zeros(4)
    boot=np.zeros((24000,4))
    rng=np.random.default_rng(234501)
    by={}
    for op,weight in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        pairs=[]
        for i in sorted({r["index"] for r in group}):
            a,b=sorted((r for r in group if r["index"]==i), key=lambda v:v["direction"])
            assert a["own"]==b["foe"] and a["foe"]==b["own"]
            pairs.append(np.mean([a["scores"],b["scores"]],0))
        x=np.array(pairs)
        by[op]=x.mean(0).tolist()
        pt+=weight*x.mean(0)
        boot+=weight*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    best=int(np.argmax(pt[2:]))+2
    chosen=ARMS[best] if pt[best]>=max(pt[:2])+.01-1e-12 else None
    pairs={}
    for i,j in ((2,0),(2,1),(3,0),(3,1),(2,3)):
        pairs[ARMS[i]+"/"+ARMS[j]]=dict(delta=pt[i]-pt[j],interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist(),
                improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    league.write_locked(OUT/"selection.json",dict(selected=chosen,scores=dict(zip(ARMS,pt.tolist(),strict=True)),paired=pairs,fixtures=rows,by_opponent=by))
    print(pt,chosen,flush=True)


def version(a,seed):
    files=[Path(__file__),OUT/"fit-lock.json",OUT/"parity.json",OUT/"selection.json",OUT/f"model-{seed}.json"]
    dest=OUT/"versions"/f"{a}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):
        panel.screen(jobs)


def report():
    stages={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","training","selection","fitting","select","screen")}
    assert not any(stages.values())
    r=data.read(OUT/"selection.json")
    matches=r["fixtures"]
    v=data.read(OUT/"verified.json")
    proof=data.read(OUT/"parity.json")
    m=["# Choosing a PPO-guided planner from the opening matchup","",
       f"Both fixed policies played the same 640 fitting fixtures, giving the selector both terminal returns on each native starting four. At play time it chooses once from the opening and the chosen planner plays the entire battle. Across {len(proof)} verification runs every routed replay matched the selected fixed player's entire transcript.","",
       "| Planner | Weighted score on 128 full games | Chose older policy / 128 | Change vs 65.94% fixed player, points [95%] |",
       "|---|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Older six-order player","Current PPO proposer","Clipped PPO opening selector","Ridge advantage selector"),strict=True)):
        count="Always" if i==0 else "Never"
        diff="—"
        if i>=2:
            count=str(sum(z["routes"][i-2]==0 for z in matches))
            d=r["paired"][a+"/"+s.NEW]
            lo,hi=d["interval"]
            diff=f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
        m.append(f"| {title} | {r['scores'][a]:.2%} | {count} | {diff} |")
    if v["screen"]:
        sc=v["screen"]
        m+=["",f"The promoted policy scored {sc['weighted_score']:.2%} over 640 frozen league games."]
    else:m+=["","Neither selector cleared both fixed players by one percentage point."]
    if v["confirmation"]:m+=["",f"The separate 1,280-game confirmation score was {v['confirmation']['weighted_score']:.2%}."]
    m+=["","[Locked protocol](protocol.md) · [Exact fitting opponents, teams, fours and paired rewards](training-episodes.json) · [Full-game choices and paired intervals](selection.json) · [Native replay parity](parity.json) · [Team matrix and roster slot key](../sketch5-mb-competitive-final-ppo/team-matrix.md) · [League audit](verified.json)"]
    (OUT/"README.md").write_text("\n".join(m)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=stages,training=1280,selection=128,parity=len(proof)))
    print("\n".join(m[:11]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("select","screen","report"))
    p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args()
    data.init()
    if args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

