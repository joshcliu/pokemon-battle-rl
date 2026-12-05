"""Improve a joint allied actor using the exactly measured four-action return objective."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mb_partner_proposals as evaluation
import train_mb_crossed_allies as value

study=value.study
data,league=study.data,study.league
NAME="sketch5-mb-crossed-policy-iteration"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARM="crossedreturnactor"
ARCHIVED_TRIAL=evaluation.trial
TEMPERATURE=.10
KL=.10
RIDGE=.05


def train(rows,seed):
    cases=[];weights=[]
    for op in league.OPPONENTS[-2:]:
        sub={}
        for r in rows:
            if r["op"]==op and not r["validation"]:sub.setdefault(r["index"],[]).append(r)
        for group in sub.values():
            for r in group:
                b=r["board"];x=value.design(b["embeddings"][seed],b["orders"],b["scores"])
                cases.append((np.column_stack(x),b["scores"],r["outcomes"].mean(0)))
                weights.append(.5/(len(sub)*len(group)))
    dtype=torch.float64
    x=torch.tensor(np.stack([c[0] for c in cases]),dtype=dtype)
    b=torch.tensor(np.stack([c[1] for c in cases]),dtype=dtype)/TEMPERATURE
    y=torch.tensor(np.stack([c[2] for c in cases]),dtype=dtype)
    w=torch.tensor(weights,dtype=dtype)
    scale=torch.sqrt(w@(x.square().mean(1))).clamp_min(.015)
    x=x/scale
    ref=b.log_softmax(1)
    advantages=y-(ref.exp()*y).sum(1,keepdim=True)
    theta=torch.zeros(x.shape[-1],dtype=dtype,requires_grad=True)
    optimizer=torch.optim.LBFGS([theta],max_iter=70,lr=.6,line_search_fn="strong_wolfe")
    def objective():
        optimizer.zero_grad()
        residual=torch.tanh(x@theta)
        lp=(b+residual).log_softmax(1);pi=lp.exp()
        utility=(pi*(advantages-KL*(lp-ref))).sum(1)
        loss=-(w*utility).sum()+RIDGE*theta.square().sum()
        loss.backward();return loss
    optimizer.step(objective)
    assert torch.isfinite(theta).all()
    return dict(seed=seed,scale=scale.tolist(),theta=theta.detach().tolist(),
                temperature=TEMPERATURE,kl=KL,ridge=RIDGE,fit_boards=len(cases))


def choose(design,base,model):
    x=np.column_stack(design)/np.asarray(model["scale"])
    lp=np.asarray(base)/model["temperature"]+np.tanh(x@model["theta"])
    return int(np.flatnonzero(lp>=lp.max()-1e-9)[0])


def fit():
    rows=value.dataset()
    models={s:train(rows,s) for s in data.SEEDS}
    for s,p in models.items():league.write_locked(OUT/f"actor-{s}.json",p)
    held=[]
    for r in rows:
        if not r["validation"]:continue
        s,b=r["seed"],r["board"]
        k=choose(value.design(b["embeddings"][s],b["orders"],b["scores"]),b["scores"],models[s])
        y=r["outcomes"].mean(0)
        held.append(dict(index=r["index"],key=r["key"],op=r["op"],chosen=k,delta=y[k]-y[0]))
    estimate=0.;boot=np.zeros(15000);rng=np.random.default_rng(762956)
    for op in league.OPPONENTS[-2:]:
        ids=sorted({row["index"] for row in held if row["op"]==op})
        v=np.array([np.mean([row["delta"] for row in held if row["index"]==i]) for i in ids])
        estimate+=.5*v.mean();boot+=.5*v[rng.integers(len(v),size=(len(boot),len(v)))].mean(1)
    result=dict(delta=estimate,interval=np.quantile(boot,[.025,.975]).tolist(),held=held,
        changed=sum(r["chosen"]!=0 for r in held),fit=sum(not r["validation"] for r in rows))
    league.write_locked(OUT/"branches.json",result)
    print(result["fit"],len(held),estimate,result["interval"],result["changed"],flush=True)


def policy(seed,own,foe,audit=None):
    ordinary=study.incumbent.policy(seed,own,foe,"modalreply")
    model=data.read(OUT/f"actor-{seed}.json")
    def act(match,view,raw):
        def plan(*args):
            r=data.ORIGINAL_PLANNER(*args)
            if r["ids"] is None:return r
            if audit is not None:audit["searched"]+=1
            actions=r["pairs"][r["ids"]].tolist()
            scores=r["values"]+r["gap"];parent=actions.index(r["action"])
            squares=study.alternatives(actions,scores,parent)
            if not squares:return r
            if audit is not None:audit["eligible"]+=1
            _,ids=max(squares,key=lambda x:x[0])
            cells=[actions[k] for k in ids]
            orders=[league.text_choice(view,a).removeprefix("/choose ") for a in cells]
            feats=value.design(study.embedding.semantic(seed,raw,cells),orders,scores[ids])
            k=choose(feats,scores[ids],model)
            if audit is not None:audit["changed_slots"]+=int(k!=0)
            return dict(r,action=cells[k])
        with patch.object(league,"plan",plan):return ordinary(match,view,raw)
    return act


def trial(task):
    with patch.object(evaluation,"RUN",RUN),patch.object(evaluation,"policy",policy):
        ARCHIVED_TRIAL(task)


def version(arm,s):
    refs=[Path(__file__),OUT/"deps.json",OUT/"selection.json",OUT/f"actor-{s}.json",
          study.incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    dest=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return study.incumbent.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,own,foe)
    with patch.object(league,"battle_policy",factory):league.play(task)


def run(stage,jobs):
    refs=[Path(__file__),Path(value.__file__),Path(evaluation.__file__),OUT/"protocol.md",study.OUT/"inputs.json",study.OUT/"collection.json"]
    league.write_locked(OUT/"deps.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    if stage=="fit":fit();return
    if stage=="select":
        with patch.object(evaluation,"RUN",RUN),patch.object(evaluation,"OUT",OUT),patch.object(evaluation,"trial",trial):
            evaluation.select(jobs)
        return
    with patch.object(evaluation,"OUT",OUT),patch.object(evaluation,"ARM",ARM),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
        evaluation.screen(jobs)
    v=data.read(OUT/"branches.json");s=data.read(OUT/"selection.json");r=data.read(OUT/"verified.json")
    a=s["audit"]
    md=["# Does directly optimizing joint-action returns help?","",
        f"Training a joint actor to maximize terminal returns changed the matched 128-game validation score from {100*s['control']:.2f}% to {100*s['candidate']:.2f}%. Its change was {100*s['delta']:+.2f} points [paired 95% interval {100*s['interval'][0]:+.2f}, {100*s['interval'][1]:+.2f}]. The actor changed {a['changed_slots']} of {a['eligible']} eligible choices on its validation trajectories.",
        "",f"At {len(v['held'])} separately held-out four-action positions the policy changed {v['changed']} choices. Its measured change in branch win probability was {100*v['delta']:+.2f} points [{100*v['interval'][0]:+.2f}, {100*v['interval'][1]:+.2f}]. Training reused all {v['fit']} fitting positions and their eight independently matched draws. The frozen contextual transformer, original shortlist and native BC previews were shared with the two value heads.",
        "","The loss computes how much terminal reward the actor would earn by assigning probability to each measured joint move, with a penalty for departing from the incumbent. This is one policy-improvement step using incumbent trajectories and continuations. During play the actor uses the highest-scoring legal pair."]
    if r["screen"]:md+=["",f"The separate 640-game frozen league score was {100*r['screen']['weighted_score']:.2f}%."]
    else:md+=["","The full-game validation gain did not reach the prespecified one-point threshold for league promotion."]
    if r["confirmation"]:md.append(f"The separate 1,280-game confirmation score was {100*r['confirmation']['weighted_score']:.2f}%.")
    md+=["","[Protocol](protocol.md) · [Fitting and validation team matrix and submitted fours](../sketch5-mb-crossed-allies/collection.json) · [128 paired validation outcomes](selection.json) · [Branch diagnostics](branches.json) · [League result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","select","screen"));ap.add_argument("--jobs",type=int,default=18)
    args=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    run(args.stage,args.jobs)

