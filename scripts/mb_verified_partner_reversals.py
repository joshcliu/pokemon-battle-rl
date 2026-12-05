"""Check exact partner preference reversals against matched native terminal outcomes."""
import argparse
from itertools import combinations
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import torch

import mb_competitive_final_ppo as s

data,league,OUTER=s.data,s.league,s.old
NAME="sketch5-mb-verified-partner-reversals"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME


def rectangle(actions,values):
    ix={tuple(a):j for j,a in enumerate(actions)}
    best=int(np.argmax(values))
    x,y=actions[best]
    picked=None
    margin=0.
    for u,v in actions:
        if x==u or y==v or (x,v) not in ix or (u,y) not in ix:
            continue
        anchor,other=ix[x,y],ix[u,v]
        for side,a,b in (("left",ix[u,y],ix[x,v]),("right",ix[x,v],ix[u,y])):
            p,q=values[anchor]-values[a],values[b]-values[other]
            strength=min(abs(p),abs(q)) if p*q<0 else 0.
            if strength>margin:
                assert p>0 and q<0
                margin=strength
                picked=dict(side=side,actions=[actions[j] for j in (anchor,a,b,other)],forecast=[p,-q])
    assert picked is not None
    return picked


def path(i):
    return RUN/"rectangles"/f"{i}.json"


@torch.no_grad()
def recover(r):
    if path(r["index"]).exists():return
    b=data.load_gzip(s.rootfile(r["index"]))["kept"]["targeted"]
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        for step in b["prefix"]:m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==b["digest"]
        ctl=s.original.policy(r["seed"],s.PARENT,r["own"],r["foe"],{})
        entry={}
        def record(*args):
            res=s.CUSTOM(*args)
            acts=res["pairs"][res["ids"]].tolist()
            result=rectangle(acts,res["values"])
            assert abs(min(result["forecast"])-b["reversal"])<1e-9
            assert result["actions"][0]==b["actions"][0]==res["action"]
            entry.update(result)
            entry["orders"]=[league.text_choice(m.view,a).removeprefix("/choose ") for a in entry["actions"]]
            return res
        with patch.object(s.original,"custom",record):
            ctl(m,m.view,data.batch_obs(m.obs()))
        assert len(entry["actions"])==4 and len(set(map(tuple,entry["actions"])))==4
        league.write_locked(path(r["index"]),dict(index=r["index"],request=b["request"],digest=b["digest"],**entry))
    finally:m.battle.close()


def save_path(i,draw):
    return RUN/"extra"/f"{i}-{draw}.json"


def finish(task):
    r,e,d=task
    dest=save_path(r["index"],d)
    if dest.exists():return
    b=data.load_gzip(s.rootfile(r["index"]))["kept"]["targeted"]
    missing=[a for a in e["actions"] if a not in b["actions"]]
    actions=([b["actions"][0]] if d==0 else [])+missing
    with patch.object(data.old.probe,"RUN",s.RUN):
        m=data.old.probe.branch_match()
    m.opponent=s.players()[1]
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    ctl=s.original.policy(r["seed"],s.PARENT,r["own"],r["foe"],{})
    key=s.digest("terminal",r["index"],b["request"],d)
    scores=[]
    for a in actions:
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for step in b["prefix"]:m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==e["digest"] and m.battle.turn==b["turn"]
        m.requests=len(b["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        rng=int.from_bytes(key[8:12],"little")
        torch.manual_seed(rng)
        m.opponent.generator.manual_seed(rng)
        done,reward=m.step(a)
        while not done:done,reward=m.step(ctl(m,m.view,data.batch_obs(m.obs())))
        scores.append((1+reward)/2)
    league.write_locked(dest,dict(index=r["index"],request=b["request"],digest=e["digest"],draw=d,actions=actions,scores=scores))


def collect(stage,jobs):
    rr=[r for r in data.read(s.OUT/"boards.json") if r["picks"]["targeted"]["reversal"]>.005]
    if stage=="lock":
        refs=[Path(__file__),OUT/"protocol.md",s.OUT/"boards.json",s.OUT/"inputs.json"]
        league.write_locked(OUT/"inputs.json",dict(fixtures=[r["index"] for r in rr],hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
        OUTER.exp.pool(recover,[r for r in rr if not path(r["index"]).exists()],jobs)
        league.write_locked(OUT/"rectangles.json",[data.read(path(r["index"])) for r in rr])
        print("locked rectangles",len(rr),flush=True)
        return
    records={e["index"]:e for e in data.read(OUT/"rectangles.json")}
    tasks=[(r,records[r["index"]],d) for r in rr for d in range(6 if r["validation"] else 4) if not save_path(r["index"],d).exists()]
    rng=np.random.default_rng(64578)
    OUTER.exp.pool(finish,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def summarize():
    rr={r["index"]:r for r in data.read(s.OUT/"boards.json")}
    total=0
    rows=[]
    checks=0
    for e in data.read(OUT/"rectangles.json"):
        i=e["index"]
        r=rr[i]
        orig=r["picks"]["targeted"]
        outcomes=[]
        for d in range(6 if r["validation"] else 4):
            first=data.read(s.end_path(i,e["request"],d))
            second=data.read(save_path(i,d))
            assert first["digest"]==second["digest"]==e["digest"]
            y={tuple(a):p for a,p in zip(orig["actions"],first["scores"],strict=True)}
            for a,p in zip(second["actions"],second["scores"],strict=True):
                if tuple(a) in y:
                    assert y[tuple(a)]==p
                    checks+=1
                y[tuple(a)]=p
            total+=len(second["scores"])
            outcomes.append([y[tuple(a)] for a in e["actions"]])
        y=np.array(outcomes)
        n=len(y)
        advantage=[]
        for cut in combinations(range(n),n//2):
            fit=list(cut)
            test=sorted(set(range(n))-set(cut))
            mean=y[fit].mean(0)
            joint=int(mean.argmax())
            unary=int(mean[1]+mean[3]>mean[0]+mean[2])+2*int(mean[2]+mean[3]>mean[0]+mean[1])
            value=y[test].mean(0)
            advantage.append([value[joint]-value[0],value[unary]-value[0],value[joint]-value[unary]])
        ay=y.mean(0)
        left=ay[0]-ay[1]
        right=ay[3]-ay[2]
        rows.append(dict(**e,own=r["own"],foe=r["foe"],seed=r["seed"],op=r["op"],validation=r["validation"],draws=outcomes,
            margins=[left,right],metrics=[left,right,(left+right)/2,float(min(left,right)>0),*np.mean(advantage,axis=0)]))
    assert checks==len(rows)
    stats={}
    for held,label in ((False,"fitting"),(True,"held")):
        group=[r for r in rows if r["validation"]==held]
        p=np.zeros(7)
        boot=np.zeros((24000,7))
        rng=np.random.default_rng(81738)
        for op in s.CHAMPIONS:
            x=np.array([r["metrics"] for r in group if r["op"]==op])
            p+=.5*x.mean(0)
            boot+=.5*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        stats[label]=dict(boards=len(group),both=sum(bool(min(r["margins"])>0) for r in group),
           ties=sum(0 in r["margins"] for r in group),metrics={k:dict(mean=p[j],interval=np.quantile(boot[:,j],[.025,.975]).tolist())
               for j,k in enumerate(("native_partner","alternate_partner","aligned","strict","joint_gain","additive_gain","joint_minus_additive"))})
    league.write_locked(OUT/"terminal.json",dict(added_games=total,checks=checks,stats=stats,fixtures=rows))
    md=["# Which forecast partner reversals survive to match end?","",
        f"The planner identified {len(rows)} strict reversals on targeted champion positions. Every four-cell payoff table was restored by exact command identity. The experiment added {total:,} terminal games, including {checks} repeated reference actions whose outcomes matched the original branches.","",
        "| Roster split | Both predicted signs repeat | At least one tied margin | Mean signed terminal margin [95%], points | Joint minus independently chosen commands on fresh draws, points [95%] |",
        "|---|---:|---:|---:|---:|"]
    for k in ("fitting","held"):
        u=stats[k]
        def ci(n):
            x=u["metrics"][n]
            return f"{100*x['mean']:+.2f} [{100*x['interval'][0]:+.2f}, {100*x['interval'][1]:+.2f}]"
        md.append(f"| {k} | {u['both']} / {u['boards']} | {u['ties']} | {ci('aligned')} | {ci('joint_minus_additive')} |")
    md+=["","For strict agreement both effects must have the forecast sign when scored to terminal. The separate joint-versus-additive statistic chooses with half the simulator draws and checks the other half. The two statistics answer different questions. Each champion gets equal weight.","","[Locked protocol](protocol.md) · [Every team, four joint orders and terminal outcome](terminal.json) · [Parent full-game experiment](../sketch5-mb-competitive-final-ppo/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:8]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","end","report"))
    p.add_argument("--jobs",type=int,default=16)
    a=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":summarize()
    else:collect(a.stage,a.jobs)

