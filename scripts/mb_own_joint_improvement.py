"""Direct counterfactual policy gradients for our own two allied turn commands."""
import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_joint_response as reference
import mb_reply_return_gate as gate

ev=reference.ev
data=ev.data
league=data.league
OUT=data.ROOT/"results/sketch5-mb-own-joint-improvement"
RUN=data.ROOT/"runs/sketch5-mb-own-joint-improvement"
ARMS=("owndirectadd","owndirectjoint")


@torch.no_grad()
def features(seed,raw,actions,short_count):
    contextual=data.context
    module,encoder=contextual.trained(seed)
    pairs=torch.tensor(actions)[None]
    emb=contextual.contextual(encoder,raw["observation"])
    phi=torch.zeros(1,len(actions),len(contextual.previous.FEATURES))
    singles=[]
    with module.single.register_forward_hook(lambda m,args,y:singles.append(y[0].numpy())):
        module(emb,raw["observation"],pairs,phi,encoder)
    a,b=singles
    unique=lambda col:np.unique(np.asarray(actions)[:short_count,col],return_index=True)[1]
    ca=a-a[unique(0)].mean(0);cb=b-b[unique(1)].mean(0)
    return np.concatenate([a+b,ca*cb],1).astype(np.float32)


def row_path(i,r):return RUN/"features"/f"{i}-{r}.pkl.gz"


@torch.no_grad()
def cache(args):
    i,route=args;dest=row_path(i,route)
    if dest.exists():return
    r=gate.root(i,route);p=r["chosen"]
    short=p["shortlist"]
    assert p["actions"][1]==short[int(np.argmax(p["learned_choice_scores"]))]
    actions=short+[a for a in p["actions"] if a not in short]
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        for step in p["prefix"]:m.battle.step(step["choices"])
        assert gate.observation(m)==p["digest"]
        raw=data.batch_obs(m.obs())
        fs={s:features(s,raw,actions,len(short)) for s in data.SEEDS}
    finally:m.battle.close()
    data.save_gzip(dest,dict(seed=r["seed"],index=i,route=route,op=r["op"],validation=r["validation"],
            features=fs,actions=actions,base=p["learned_choice_scores"],selected=[actions.index(a) for a in p["actions"]],
            rectangle=p["rectangle"],digest=p["digest"]))


def prepare(jobs):
    g=data.read(gate.GATE/"data.json")
    rows=[r for r in g["fixtures"] if r.get("orders") and not r["shared"]]
    refs=(Path(__file__),OUT/"protocol.md",gate.GATE/"data.json",data.OUT/"supervised-inputs.json")
    league.write_locked(OUT/"inputs.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        list(pool.map(cache,[(r["index"],r["route"]) for r in rows]))
    result=[]
    for r in rows:
        row=data.load_gzip(row_path(r["index"],r["route"]))
        row["y"]=np.mean(r["outcomes"],axis=0)
        result.append(row)
    return result


def arrange(row,s):
    x=row["features"][s];ids=np.asarray(row["selected"])
    keep=ids<len(row["base"]);ids=ids[keep]
    assert keep[:2].all()
    base=np.asarray(row["base"])[ids]
    assert int(base.argmax())==1 or np.isclose(base[1],base.max())
    return x[ids],base,row["y"][keep],bool(row["rectangle"] and len(ids)==4)


def fit(rows,s):
    target=data.read(league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(926100+s)
    cases=[];weights=[]
    for op,w in target.items():
        group=[r for r in rows if not r["validation"] and r["op"]==op]
        pairs=sorted({r["index"] for r in group})
        for i in rng.choice(pairs,size=len(pairs)):
            paths=[r for r in group if r["index"]==i]
            for r in paths:
                cases.append(arrange(r,s));weights.append(w/len(pairs)/len(paths))
    count=len(cases);width=cases[0][0].shape[1];half=width//2
    x=torch.zeros(count,4,width,dtype=torch.float64);b=torch.full((count,4),-1e4,dtype=torch.float64)
    y=torch.zeros_like(b);complete=torch.zeros(count,dtype=torch.bool)
    for j,(feat,prior,returns,full) in enumerate(cases):
        n=len(feat);x[j,:n]=torch.from_numpy(feat-feat.mean(0))
        b[j,:n]=8*torch.from_numpy(prior);y[j,:n]=torch.from_numpy(returns-returns.mean());complete[j]=full
    ws=torch.tensor(weights,dtype=torch.float64);ws/=ws.sum()
    mask=b>-1000
    scale=torch.sqrt(((x.square()*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]*ws[:,None]).sum(0)).clamp_min(.04)
    x=x/scale
    logref=b.log_softmax(1)
    params={}
    for arm in ARMS:
        theta=torch.zeros(width,dtype=torch.float64,requires_grad=True)
        optimizer=torch.optim.LBFGS([theta],lr=.5,max_iter=55,line_search_fn="strong_wolfe")
        def objective():
            optimizer.zero_grad()
            change=x[:,:,:half]@theta[:half]
            if arm=="owndirectjoint":change=change+(x[:,:,half:]@theta[half:])*complete[:,None]
            change=.4*(change/.4).tanh()
            lp=(b+change).log_softmax(1);pi=lp.exp()
            value=(pi*y).sum(1)-.2*(pi*(lp-logref)).sum(1)
            loss=-(ws*value).sum()+.01*theta.square().sum()
            loss.backward();return loss
        optimizer.step(objective)
        assert torch.isfinite(theta).all()
        params[arm]=dict(scale=scale.tolist(),theta=theta.detach().tolist(),fit_rows=count,complete_rows=int(complete.sum()),seed=s)
        league.v1.save(OUT/f"{arm}-{s}.json",params[arm])
    return params


def choose(x,b,params,joint):
    f=(x-x.mean(0))/np.asarray(params["scale"])
    w=np.asarray(params["theta"])
    h=len(w)//2
    d=f[:,:h]@w[:h]
    if joint:d+=f[:,h:]@w[h:]
    delta=.4*np.tanh(d/.4)
    score=8*np.asarray(b)+delta
    best=int(np.argmax(b))
    return best if score[best]>=score.max()-1.e-9 else int(score.argmax())


def validate(rows,models):
    records=[]
    for r in rows:
        if not r["validation"]:continue
        # Use this fixture's actual encoder/checkpoint seed and the matching fitted head.
        s=r["seed"];x,b,y,full=arrange(r,s)
        # Residuals are computed on the full eight-command deployment shortlist, then choices
        # are restricted to the alternatives for which we measured outcomes.
        all_x=r["features"][s][:len(r["base"])]
        ids=np.asarray(r["selected"]);ids=ids[ids<len(r["base"])]
        outcomes=[]
        for arm in ARMS:
            k=models[s][arm];scale=np.asarray(k["scale"]);w=np.asarray(k["theta"]);h=len(w)//2
            f=(all_x-all_x.mean(0))/scale
            corr=f[:,:h]@w[:h]
            if arm==ARMS[1]:corr+=f[:,h:]@w[h:]
            scores=(8*np.asarray(r["base"])+.4*np.tanh(corr/.4))[ids]
            choice=1 if scores[1]>=scores.max()-1e-9 else int(scores.argmax())
            outcomes.append(float(y[choice]-y[1]))
        records.append(dict(index=r["index"],route=r["route"],op=r["op"],gain=outcomes,complete=full))
    weights=data.read(league.OUT/"weights.json")["weights"]
    estimate=np.zeros(3);boot=np.zeros((20000,3));rng=np.random.default_rng(921733)
    present=sum(w for op,w in weights.items() if any(r["op"]==op for r in records))
    for op,w in weights.items():
        matches=sorted({r["index"] for r in records if r["op"]==op})
        if not matches:continue
        vals=np.asarray([np.mean([r["gain"] for r in records if r["index"]==i and r["op"]==op],axis=0) for i in matches])
        vals=np.column_stack((vals,vals[:,1]-vals[:,0]))
        estimate+=w/present*vals.mean(0);boot+=w/present*vals[rng.integers(0,len(vals),(len(boot),len(vals)))].mean(1)
    metrics={a:dict(delta=estimate[j],interval=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,a in enumerate((*ARMS,"interaction_minus_additive"))}
    promoted=[a for a in ARMS if metrics[a]["delta"]>=.02 and metrics[a]["interval"][0]>0]
    league.v1.save(OUT/"validation.json",dict(metrics=metrics,promoted=promoted,heldout=records,
        unique_fit_boards=sum(not r["validation"] for r in rows),complete_fit=sum(arrange(r,r["seed"])[3] for r in rows if not r["validation"]),
        unique_validation_boards=len(records),complete_validation=sum(r["complete"] for r in records),
        validation_matchups=len({r["index"] for r in records})))
    print(metrics,"promoted",promoted,flush=True)


def version(arm,seed):
    refs=[Path(__file__),OUT/"protocol.md",OUT/"inputs.json",OUT/"validation.json",OUT/f"{arm}-{seed}.json",
          data.OUT/"versions"/f"learnedreply-{seed}.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def policy(seed,own,foe,arm):
    ordinary=data.policy(seed,own,foe,gate.fitted(seed))
    params=data.read(OUT/f"{arm}-{seed}.json")
    def act(m,v,obs):
        def plan(*args):
            r=data.ORIGINAL_PLANNER(*args)
            if r["ids"] is None:return r
            shortlist=r["pairs"][r["ids"]].tolist()
            f=features(seed,obs,shortlist,len(shortlist))
            i=choose(f,r["values"]+r["gap"],params,arm==ARMS[1])
            return dict(r,action=shortlist[i])
        with patch.object(league,"plan",plan):return ordinary(m,v,obs)
    return act


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    def factory(kind,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(kind,s,own,foe,role,checkpoint)
        return policy(s,own,foe,arm)
    with patch.object(league,"battle_policy",factory):league.play(task)


def screen(jobs):
    promoted=data.read(OUT/"validation.json")["promoted"];results={}
    def run(arm,panel):
        with patch.object(reference,"pair",SimpleNamespace(OUT=OUT)),patch.object(reference,"play",play),patch.object(reference,"version",version):
            reference.run(arm,panel,jobs)
    for arm in promoted:
        run(arm,"screen");r=ev.evaluation.verify(arm,"screen",640)
        r["against_incumbent"]=ev.evaluation.compare(ev.evaluation.label("learnedreply"),ev.evaluation.label(arm),"screen",list(data.SEEDS))
        confirm=None
        if r["weighted_score"]>=.70:
            run(arm,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirm=ev.evaluation.verify(arm,"confirmation",1280)
        results[arm]=dict(screen=r,confirmation=confirm)
    league.v1.save(OUT/"verified.json",dict(results=results))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","screen"));ap.add_argument("--jobs",type=int,default=12)
    args=ap.parse_args();data.init()
    if args.stage=="fit":
        rows=prepare(args.jobs);validate(rows,{s:fit(rows,s) for s in data.SEEDS})
    else:screen(args.jobs)

