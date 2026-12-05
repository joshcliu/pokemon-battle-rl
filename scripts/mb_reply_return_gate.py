"""Train a before-search policy switch on paired terminal wins at actual disagreements."""
import argparse
import functools
import hashlib
import multiprocessing
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_contextual_reply_learning as data
import mb_midgame_plan as midgame
import train_mb_contextual_replies as response
from vgc_posttrain import Match,batch_obs,players

DRAWS=6
ROUTES=("context","response")
GATE=data.OUT/"gate"
WORK=data.RUN/"gate"


@functools.lru_cache(maxsize=4)
def fitted(seed):
    return data.read(response.checkpoint(seed))


def features(view):
    pos=midgame.projection(view)
    if not midgame.valid(pos):return None
    more=[min(20,pos["turn"])/10,pos["vacancies"]/2,len(pos["unknown"])/6]
    for team in (pos["own"],pos["foe"]):
        live=[a for a in team if a]
        more.extend((len(live)/2,sum(a["hp"]<.35 for a in live)/2,sum(bool(a["first"]) for a in live)/2,
             sum(bool(a.get("protect")) for a in live)/2,sum(bool(a.get("last")) for a in live)/2))
    return np.concatenate((midgame.features(pos),np.asarray(more))).astype(np.float64)


def selected():
    rng=np.random.default_rng(79220037)
    all_rows=data.fixture_bank()
    out=[]
    for val,nums in ((False,(15,15,15,42,41)),(True,(4,4,4,10,10))):
        for op,n in zip(data.league.OPPONENTS,nums,strict=True):
            group=[r for r in all_rows if r["validation"]==val and r["op"]==op]
            out.extend(group[i] for i in rng.permutation(len(group))[:n])
    assert len(out)==160
    return out


def root_file(i,route):
    return WORK/"roots"/f"{i}-{route}.pkl.gz"


def observation(m):
    return data.old.digest(m.obs())


@torch.no_grad()
def collect_root(task):
    r,route=task
    dest=root_file(r["index"],route)
    if dest.exists():return
    own,foe,seat,op,seed=(r[k] for k in ("own","foe","seat","op","seed"))
    sim=1_887_030_000+37*r["index"]
    options=[data.policy(seed,own,foe,params) for params in (None,fitted(seed))]
    m=Match();data.league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700_000_000)
    rng=np.random.default_rng([89523940,sim])
    rare=bool(rng.integers(2))
    seen=[];requests=0
    while True:
        audited=[]
        for policy in options:
            log={}
            def capture(*args):
                result=data.ORIGINAL_PLANNER(*args)
                if result["ids"] is not None:
                    log.update(shortlist=result["pairs"][result["ids"]].tolist(),score=(result["values"]+result["gap"]).tolist(),
                               legal=result["pairs"].tolist(),worlds=result["worlds"])
                return result
            with patch.object(data.league,"plan",capture):
                a=policy(m,m.view,batch_obs(m.obs()))
            audited.append((a,log))
        (a,p),(b,q)=audited
        if a!=b and p and q:
            assert p["shortlist"]==q["shortlist"] and p["legal"]==q["legal"]
            acts=[a,b]
            rectangle=a[0]!=b[0] and a[1]!=b[1]
            if rectangle:
                crossed=[[a[0],b[1]],[b[0],a[1]]]
                rectangle=all(c in p["legal"] for c in crossed)
                if rectangle:acts.extend(crossed)
            x=features(m.view)
            assert x is not None
            seen.append(dict(request=requests,turn=m.battle.turn,actions=acts,rectangle=rectangle,
                original_choice_scores=p["score"],learned_choice_scores=q["score"],shortlist=p["shortlist"],
                orders=[data.league.text_choice(m.view,z).removeprefix("/choose ") for z in acts],x=x,
                prefix=m.battle.input_log[2:].copy(),digest=observation(m),world_counts=[p["worlds"],q["worlds"]]))
        done,reward=m.step(a if route=="context" else b);requests+=1
        if done:break
    cases=[s for s in seen if s["rectangle"]] if rare and any(s["rectangle"] for s in seen) else seen
    pick=cases[int(rng.integers(len(cases)))] if cases else None
    data.save_gzip(dest,dict(**r,route=route,sim=sim,reward=reward,requests=requests,disagreements=len(seen),
                  rectangles=sum(z["rectangle"] for z in seen),eligible=len(cases),chosen=pick,
                  lineup=m.lineup,opponent_lineup=m.opponent.lineup))


@functools.lru_cache(maxsize=32)
def root(i,route):return data.load_gzip(root_file(i,route))


def unique(i,route):
    if route=="context":return route
    a,b=[root(i,k)["chosen"] for k in ROUTES]
    if a and b and a["prefix"]==b["prefix"] and a["digest"]==b["digest"]:
        assert a["actions"]==b["actions"]
        return "context"
    return route


def path(i,route,draw):
    return WORK/"endings"/f"{i}-{route}-{draw}.json"


@torch.no_grad()
def finish(task):
    i,route,draw=task
    out=path(i,route,draw)
    if out.exists():return
    r=root(i,route);board=r["chosen"]
    own,foe,seat,op,seed,sim=(r[k] for k in ("own","foe","seat","op","seed","sim"))
    follow=data.context.policy(seed,own,foe,"heuristic")
    with patch.object(data.old.probe,"RUN",WORK):
        m=data.old.probe.branch_match()
    m.opponent=players()[1];data.league.league_opponent(m,op,own,foe)
    key=hashlib.sha256(f"public-reply-return-{sim}-{board['request']}-{draw}".encode()).digest()
    scores=[]
    for a in board["actions"]:
        m.reset(own,foe,sim,seat,preview="native")
        assert [m.lineup,m.opponent.lineup]==[r["lineup"],r["opponent_lineup"]]
        for step in board["prefix"]:m.battle.step(step["choices"])
        assert observation(m)==board["digest"] and m.battle.turn==board["turn"]
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        m.opponent.generator.manual_seed(sim+4062573+38719*draw)
        done,reward=m.step(a)
        while not done:
            done,reward=m.step(follow(m,m.view,batch_obs(m.obs())))
        scores.append((1+reward)/2)
    data.league.v1.save(out,dict(i=i,route=route,draw=draw,digest=board["digest"],orders=board["orders"],scores=scores))


def dataset():
    items=[];fixtures=[];total=0;reused=0
    for fixture in selected():
        i=fixture["index"]
        for route in ROUTES:
            r=root(i,route);board=r["chosen"]
            meta={k:v for k,v in r.items() if k!="chosen"}
            if board:
                actual=unique(i,route)
                rows=[data.read(path(i,actual,d)) for d in range(DRAWS)]
                assert all(x["digest"]==board["digest"] and x["orders"]==board["orders"] and x["draw"]==j for j,x in enumerate(rows))
                y=np.array([x["scores"] for x in rows])
                assert y.shape==(DRAWS,len(board["actions"])) and np.isin(y,[0,.5,1]).all()
                total+=y.size;reused+=y.size*(actual!=route)
                meta.update({k:v for k,v in board.items() if k not in ("x","prefix")},outcomes=y.tolist(),shared=actual!=route)
                items.append((r,board["x"],y))
            fixtures.append(meta)
    data.league.v1.save(GATE/"data.json",dict(fixtures=fixtures,rows=len(items),new_terminal_games=total-reused,shared_labels=reused))
    return items


def fit_model(items,seed):
    # Sample whole team pairs so the two rollout paths always stay together.
    rng=np.random.default_rng(726491+seed)
    w=data.read(data.league.OUT/"weights.json")["weights"]
    xs=[];ys=[];weights=[]
    for op,weight in w.items():
        keys=sorted({r["index"] for r,_,_ in items if r["op"]==op and not r["validation"]})
        assert keys
        for i in rng.choice(keys,len(keys)):
            group=[(x,float((y[:,1]-y[:,0]).mean())) for r,x,y in items if r["index"]==i]
            for x,y in group:
                xs.append(x);ys.append(y);weights.append(weight/len(keys)/len(group))
    x=np.asarray(xs);y=np.asarray(ys);weights=np.asarray(weights);weights/=weights.sum()
    mean=weights@x
    sd=np.sqrt(np.maximum(weights@(x-mean)**2,.04))
    z=np.column_stack((np.ones(len(x)),(x-mean)/sd))
    ridge=np.eye(z.shape[1]);ridge[0,0]=.02
    beta=np.linalg.solve((z.T*weights)@z+ridge,z.T@(weights*y))
    return dict(seed=seed,mean=mean.tolist(),sd=sd.tolist(),intercept=float(beta[0]),beta=beta[1:].tolist())


def advantage(model,x):
    return model["intercept"]+((x-np.asarray(model["mean"]))/model["sd"])@model["beta"]


def gate_file(seed):return GATE/f"gate-{seed}.json"


def fit_all():
    items=dataset()
    models={s:fit_model(items,s) for s in data.SEEDS}
    for s,model in models.items():data.league.v1.save(gate_file(s),model)
    rows=[]
    for r,x,y in items:
        y1=float((y[:,1]-y[:,0]).mean())
        prediction=[float(advantage(m,x)) for m in models.values()]
        rows.append(dict(index=r["index"],op=r["op"],route=r["route"],held=r["validation"],gain=y1,
                         predicted=prediction,gated_gain=np.mean([y1*(z>0) for z in prediction]).item()))
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    metrics={}
    for label,flag in (("fitting",False),("validation",True)):
        grouped={}
        for r in rows:
            if r["held"]!=flag:continue
            grouped.setdefault((r["op"],r["index"]),[]).append([r["gain"],r["gated_gain"],r["gated_gain"]-r["gain"]])
        rng=np.random.default_rng(792101)
        estimate=np.zeros(3);boot=np.zeros((20000,3))
        remaining=sum(w for op,w in weights.items() if any(o==op for o,i in grouped))
        for op,w in weights.items():
            vals=[np.mean(v,axis=0) for (o,i),v in grouped.items() if o==op]
            if not vals:continue
            a=np.array(vals);w/=remaining
            estimate+=w*a.mean(0);boot+=w*a[rng.integers(0,len(a),(len(boot),len(a)))].mean(1)
        metrics[label]={k:dict(estimate=float(estimate[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
                        for j,k in enumerate(("all_disagreements","gated","gate_minus_all"))}
    data.league.v1.save(GATE/"validation.json",dict(rows=rows,metrics=metrics))
    print(metrics,flush=True)


def gated_policy(seed,own,foe):
    original=data.context.policy(seed,own,foe,"heuristic")
    learned=data.policy(seed,own,foe,fitted(seed))
    model=data.read(gate_file(seed))
    def choose(m,v,obs):
        if any(v.force_switch):return original(m,v,obs)
        x=features(v)
        return (learned if x is not None and advantage(model,x)>0 else original)(m,v,obs)
    return choose


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("roots","endings","fit"))
    ap.add_argument("--jobs",type=int,default=26)
    args=ap.parse_args();data.init()
    with patch.object(data.old.probe,"RUN",WORK):bridge=data.old.probe.write_bridge()
    fixtures=selected()
    files=(Path(__file__),data.OUT/"protocol.md",data.OUT/"supervised-inputs.json",bridge,*[response.checkpoint(s) for s in data.SEEDS])
    data.league.write_locked(GATE/"inputs.json",dict(draws=DRAWS,fixtures=fixtures,hashes={str(p.relative_to(data.ROOT)):data.league.v1.filehash(p) for p in files}))
    if args.stage=="fit":return fit_all()
    if args.stage=="roots":
        work=[(r,route) for r in fixtures for route in ROUTES if not root_file(r["index"],route).exists()]
        target=collect_root
    else:
        work=[(r["index"],route,d) for r in fixtures for route in ROUTES if root(r["index"],route)["chosen"] and unique(r["index"],route)==route for d in range(DRAWS) if not path(r["index"],route,d).exists()]
        target=finish
    perm=np.random.default_rng(519271).permutation(len(work))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for n,_ in enumerate(pool.map(target,[work[i] for i in perm]),1):
            if n%32==0 or n==len(work):print(n,"/",len(work),flush=True)


if __name__=="__main__":main()

