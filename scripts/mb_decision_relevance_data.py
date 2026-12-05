"""Label real opposing orders by their effect on the six-order planner's joint decision."""
import argparse
import functools
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_reply_information as oracle
import train_mb_roster_reply as previous

games,data,league = previous.games,previous.data,previous.league
exp,inc,ei = games.exp,games.study.inc,data.context.ei
NAME="sketch5-mb-decision-weighted-replies"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
FOCUS,PLACEBO="decisionweightedreply","permuteddecisionreply"


def matrix():
    fixtures=data.fixture_bank()
    old=exp.inputs()
    earlier=fixtures+old["matrix"]+data.old.pick_fixtures()+data.read(games.study.OUT/"inputs.json")["matrix"]
    earlier+=data.read(games.study.prior.OUT/"inputs.json")["matrix"]+data.read(exp.games.OUT/"inputs.json")["matrix"]+data.read(exp.previous.OUT/"inputs.json")["matrix"]
    used={tuple(sorted((r["own"],r["foe"]))) for r in earlier}
    held=sorted({r[k] for r in fixtures if r["validation"] for k in ("own","foe")})
    train={r[k] for r in fixtures if not r["validation"] for k in ("own","foe")}
    dev=data.read(league.v1.OUT/"development.json");reserve=data.read(league.v1.OUT/"rosters.json")
    blocked=train|set(old["training_teams"]+dev["a"]+dev["b"]+reserve["test_a"]+reserve["test_b"])
    hashes=lambda teams:{league.v1.filehash(data.ROOT/k) for k in teams}
    assert hashes(held).isdisjoint(hashes(blocked))
    rng=np.random.default_rng(8432715);rows=[]
    for s in data.SEEDS:
        for op,n in zip(league.OPPONENTS,(4,4,4,10,10),strict=True):
            for _ in range(n):
                while True:
                    a,b=rng.choice(held,2,replace=False).tolist();key=tuple(sorted((a,b)))
                    if key not in used:break
                used.add(key);i=len(rows)//2
                for j,(own,foe) in enumerate(((a,b),(b,a))):
                    rows.append(dict(index=i,direction=j,own=own,foe=foe,op=op,seed=s,
                                     seat=("p1","p2")[(i+s+j)%2],sim=1325330000+43*i+j))
    assert len(rows)==256
    return rows


def oracle_helper(seed):
    source=inc.helper("modalreply").read_text()
    template=oracle.helper().read_text()
    start=template.index("    let known=false;");end=template.index("    if(!learned &&",start)
    old="    const learned=rep%4!==3 && learnedReply(b,belief,key);\n"
    assert source.count(old)==1
    source=source.replace(old,template[start:end])
    source+="\nreplyFeatures.setModel("+json.dumps(inc.ev.gate.fitted(seed))+");\n"
    dest=RUN/f"observed-{seed}.cjs"
    tmp=dest.with_suffix(f".{os.getpid()}.pending");tmp.write_text(source);tmp.replace(dest)
    return dest


def lock():
    refs=[Path(__file__),OUT/"protocol.md",Path(oracle.__file__),previous.OUT/"logits.json",games.OUT/"verified.json",
          data.ROOT/"simulator/league_reply_information.cjs",*[oracle_helper(s) for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix(),trajectories=data.fixture_bank(),
                  hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


@functools.lru_cache(maxsize=4)
def teacher(seed):
    name=RUN/f"observed-{seed}.cjs"
    with patch.object(oracle,"helper",lambda:name):return oracle.Service()


def path(r,rep):return RUN/"labels"/f"{r['index']}-{rep}.pkl.gz"


@torch.no_grad()
def replay(task):
    r,rep=task;dest=path(r,rep)
    if dest.exists():return
    a=data.load_gzip(data.filename(r,rep))
    s,own,foe=r["seed"],r["own"],r["foe"]
    historical=data.context.policy(s,own,foe,"heuristic")
    public=games.policy(s,games.ARM,own,foe,{})
    backend=inc.backend("modalreply");alt=teacher(s);regular=backend.forecast
    m=data.Match();league.league_opponent(m,r["op"],own,foe)
    m.reset(own,foe,a["sim"],r["seat"],preview="native")
    torch.manual_seed(a["sim"]+700000000)
    eligible={x["request"]:x for x in a["rows"]}
    results=[];parity=False
    for request in range(600):
        raw=data.batch_obs(m.obs())
        real=historical(m,m.view,raw)
        if request in eligible:
            row=eligible[request];assert real==row["actor"] and m.battle.turn==row["turn"]
            obs=dict(request=request,turn=row["turn"],actual=row["order"],matched=False,changed=False,used=0,worlds=0)
            forwarded=[]
            def compare(pos,orders,beliefs,depth):
                nonlocal parity
                ordinary=regular(pos,orders,beliefs,depth)
                if not parity:
                    alt.command=None
                    assert ordinary==alt.forecast(pos,orders,beliefs,depth)
                    parity=True
                alt.command=row["order"];alt.used=alt.offered=0
                informed=alt.forecast(pos,orders,beliefs,depth)
                assert len(beliefs)==8 and alt.used<=alt.offered==6
                obs.update(used=alt.used,worlds=len(ordinary),informed_worlds=len(informed),
                           matched=len(ordinary)==len(informed)==8)
                forwarded.append(informed)
                return ordinary
            def plan(model,ob,view,seed,prior,beta):
                out,record=games.study.search.capture(model,ob,view,seed,prior,beta)
                if record is not None and obs["matched"]:
                    weights=np.array(ei.CONFIGS[ei.MODE][2])
                    q=ei.backed_up_values(forwarded[0],beta,len(weights))@weights+out["gap"]
                    scores=np.asarray(record["base"]);j=int(scores.argmax());k=int(q.argmax())
                    assert record["actions"][j]==out["action"]
                    if not obs["used"]:np.testing.assert_allclose(q,scores,atol=1.e-7)
                    obs.update(changed=bool(obs["used"] and j!=k),baseline=j,informed=k,
                               actions=record["actions"],base=scores.astype("float32"),teacher=q.astype("float32"),
                               features=record["features"].astype("float32"),gap=float(q[k]-q[j]))
                return out
            with patch.object(backend,"forecast",compare),patch.object(league,"plan",plan):
                public(m,m.view,raw)
            results.append(obs)
        done,reward=m.step(real)
        if done:break
    assert done and len(results)==len(a["rows"]) and (reward,m.lineup,m.opponent.lineup,m.battle.turn)==(a["reward"],a["lineup"],a["opponent_lineup"],a["turns"])
    data.save_gzip(dest,dict(**r,rep=rep,sim=a["sim"],lineup=m.lineup,opp_lineup=m.opponent.lineup,parity=parity,rows=results))


def collect(jobs):
    fixtures=data.read(OUT/"inputs.json")["trajectories"]
    tasks=[(r,k) for r in fixtures for k in (0,1)]
    rng=np.random.default_rng(771042)
    exp.pool(replay,[tasks[i] for i in rng.permutation(len(tasks)) if not path(*tasks[i]).exists()],jobs)
    summary=[]
    for r,k in tasks:
        g=data.load_gzip(path(r,k));rows=g["rows"]
        summary.append(dict(**{a:b for a,b in g.items() if a!="rows"},positions=len(rows),
                          matched=sum(x["matched"] for x in rows),sensitive=sum(x["changed"] for x in rows),
                          hash=league.v1.filehash(path(r,k))))
    assert sum(r["positions"] for r in summary)==4676
    league.write_locked(OUT/"labels.json",summary)
    for held in (False,True):
        g=[r for r in summary if r["validation"]==held]
        print("held",held,[(k,sum(r[k] for r in g)) for k in ("positions","matched","sensitive")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","smoke","collect"));p.add_argument("--jobs",type=int,default=40)
    args=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if args.stage=="lock":lock()
    elif args.stage=="smoke":
        for op in league.OPPONENTS:
            r=next(r for r in data.fixture_bank() if r["op"]==op and not r["validation"])
            replay((r,0))
            print(op,len(data.load_gzip(path(r,0))["rows"]),flush=True)
    else:collect(args.jobs)

