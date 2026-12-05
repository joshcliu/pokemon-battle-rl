"""Compare natural-only policy improvement to augmentation with forced opposing replies."""
import argparse
import functools
import itertools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import mb_natural_payoffs as source
import train_mb_joint_payoff as payoff
import mb_partner_proposals as evaluation

study=source.study;data,league=study.data,study.league
ARMS=("payoffnatural","payoffaugmented")
TITLES=("Natural terminal outcomes","Natural and forced-reply terminal outcomes")
RIDGE=.85
BOUND=.12


def public_design(reply_design,b):
    missing=1-sum(b["mass"])
    shared=reply_design[0].copy();shared[:,-110:]=0
    return np.einsum("r,rad->ad",b["mass"],reply_design)+missing*shared


def fit_one(rows,bank,s,augmented):
    groups={}
    for r in rows:
        if r["held"]:continue
        b=r["board"];natural=np.asarray(bank[f"{r['index']}-{r['key']}"]).mean(0)
        z=payoff.design(b,s);public=public_design(z,b)
        prior=np.asarray(b["scores"])-b["scores"][0]
        p=payoff.normalized(b)
        xs=[public[1:]];ys=[(natural-natural[0]-prior)[1:]]
        ws=[np.full(3,(2/3 if augmented else 1.)/3)]
        if augmented:
            cond=r["y"].mean(0);xs.extend(z[:,1:])
            ys.extend((cond-cond[:,:1]-prior)[:,1:])
            ws.extend(np.full(3,f/9) for f in p)
        x=np.vstack(xs);y=np.concatenate(ys);w=np.concatenate(ws)
        assert np.isclose(w.sum(),1)
        groups.setdefault(r["op"],{}).setdefault(r["index"],[]).append((x,y,w))
    rng=np.random.default_rng(79295135+s);ensemble=[]
    for _ in range(4):
        xs=[];ys=[];ws=[]
        for op,g in sorted(groups.items()):
            ids=sorted(g)
            for i in rng.choice(ids,len(ids),replace=True):
                cases=g[i]
                for x,y,w in cases:
                    xs.append(x);ys.append(y);ws.append(w/(len(groups)*len(ids)*len(cases)))
        x=np.vstack(xs);y=np.concatenate(ys);w=np.concatenate(ws);assert np.isclose(w.sum(),1)
        scale=np.sqrt(w@(x*x)).clip(.04);z=x/scale
        theta=np.linalg.solve((z.T*w)@z+RIDGE*np.eye(z.shape[1]),z.T@(w*y))
        ensemble.append((theta/scale).tolist())
    return dict(seed=s,coef=ensemble,bound=BOUND,ridge=RIDGE)


def pick(b,z,model):
    prior=np.asarray(b["scores"])-b["scores"][0]
    changes=(public_design(z,b)@np.asarray(model["coef"]).T).clip(-model["bound"],model["bound"])
    lower=prior+changes.min(1)
    return int(lower.argmax()) if lower.max()>1e-8 else 0


def reversal(y):
    first=y[:2].mean(0);last=y[2:].mean(0);best=None
    for a,c in itertools.combinations(range(4),2):
        x=first[:,a]-first[:,c]
        if x[0]*x[1]>=0:continue
        priority=min(abs(x[0]),abs(x[1]))
        if best is not None and priority<=best["strength"]:continue
        z=last[:,a]-last[:,c]
        best=dict(actions=[a,c],strength=float(priority),first=x.tolist(),fresh=z.tolist(),
                  replicated=bool(np.all(x*z>0)))
    return best


def fit():
    refs=[Path(__file__),Path(payoff.__file__),source.OUT/"inputs.json",source.OUT/"natural.json",
          study.OUT/"fit-inputs.json",study.OUT/"branches.json"]
    league.write_locked(source.OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    bank=data.read(source.OUT/"natural.json")["outcomes"];rows=payoff.records();models={}
    for s in data.SEEDS:
        for a in ARMS:
            models[s,a]=fit_one(rows,bank,s,a==ARMS[1]);league.write_locked(source.OUT/f"{a}-{s}.json",models[s,a])
    held=[];examples=[]
    for r in rows:
        if not r["held"]:continue
        b=r["board"];s=r["seed"];z=payoff.design(b,s)
        k=[payoff.pick(b,z,payoff.model(a,s)) for a in payoff.ARMS]
        k.extend(pick(b,z,models[s,a]) for a in ARMS)
        y=np.asarray(bank[f"{r['index']}-{r['key']}"]).mean(0)
        score=y[k]-y[0]
        held.append(dict(index=r["index"],key=r["key"],op=r["op"],choices=k,actual=b["actual"],
                         v=[*score,score[1]-score[0],score[3]-score[2]]))
        rev=reversal(r["y"])
        if rev:
            q=study.root(r["index"])
            examples.append(dict(index=r["index"],key=r["key"],digest=b["digest"],turn=b["turn"],own=q["own"],foe=q["foe"],
                op=r["op"],seed=s,sim=q["sim"],orders=b["orders"],replies=b["replies"],scores=r["y"].tolist(),**rev))
    stats=dict(zip((*payoff.ARMS,*ARMS,"forced_comparison","augmentation"),payoff.paired(held),strict=True))
    league.write_locked(source.OUT/"branches.json",dict(held=held,metrics=stats,nominated=len(examples),
        replicated=sum(t["replicated"] for t in examples),examples=examples))
    print(len(held),stats,len(examples),sum(t["replicated"] for t in examples),flush=True)


@functools.lru_cache(maxsize=8)
def model(a,s):return data.read(source.OUT/f"{a}-{s}.json")


def policy(a,s,own,foe,audit=None):
    parent=study.policy(s,own,foe);params=model(a,s)
    def act(m,view,raw):
        def plan(*args):
            result,record=study.mixed.search.capture(*args)
            b=study.describe(raw,s,view,result,record)
            if b is None:return result
            b["embeddings"]={s:b["embedding"]}
            k=pick(b,payoff.design(b,s),params)
            if audit is not None:audit["eligible"]+=1;audit["changed"]+=int(k!=0)
            return dict(result,action=b["actions"][k])
        with patch.object(league,"plan",plan):return parent(m,view,raw)
    return act


def trial(task):
    with patch.object(payoff,"study",source),patch.object(payoff,"ARMS",ARMS),patch.object(payoff,"policy",policy):
        payoff.trial(task)


def select(jobs):
    with patch.object(payoff,"study",source),patch.object(payoff,"ARMS",ARMS),patch.object(payoff,"trial",trial),patch.object(source,"pool",study.pool,create=True):
        payoff.select(jobs)


def version(arm,s):
    refs=[source.OUT/"fit-inputs.json",source.OUT/"selection.json",source.OUT/f"{arm}-{s}.json",
          study.cross.incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    p=source.OUT/"versions"/f"{arm}-{s}.json";league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs});return p


def play(job):
    with patch.object(payoff,"study",source),patch.object(payoff,"policy",policy):payoff.play(job)


def report():
    assert all(int((source.RUN/f"{k}.status").read_text())==0 for k in ("collect","fit","select","screen"))
    bank=data.read(source.OUT/"natural.json");v=data.read(source.OUT/"verified.json")
    b=data.read(source.OUT/"branches.json");s=data.read(source.OUT/"selection.json")
    md=["# Does training against forced replies add to natural battle outcomes?","",
        f"Each measured allied move received eight terminal outcomes with the champion choosing the opening reply naturally. The archive supplied {bank['reused']:,} of {bank['terminal']:,} outcomes. Sketch5 filled the remaining {bank['new']:,} and reproduced {bank['parity']:,} existing outcomes on identical draws.",
        "","| Validation policy | Full-game win rate | Change from incumbent, points [paired 95%] |",
        "|---|---:|---:|",f"| Frozen incumbent | {s['scores']['incumbent']:.2%} | Reference |"]
    for a,title,key in zip(ARMS,TITLES,("average","conditional"),strict=True):
        d=s["paired"][key]
        md.append(f"| {title} | {s['scores'][a]:.2%} | {100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] |")
    d=s["paired"]["conditional_minus_average"]
    md+=["",f"With identical inference and model capacity, adding forced-reply training examples changed the 128-game validation score by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}].",
        "","| Training policy | Branch change against the champion’s natural reply, points [paired 95%] |","|---|---:|"]
    for k,t in zip((*payoff.ARMS,*ARMS),(*payoff.NAMES,*TITLES),strict=True):
        d=b["metrics"][k];md.append(f"| {t} | {100*d['mean']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] |")
    md+=["",f"Among {len(b['held'])} held-out positions, {b['nominated']} had a pair of allied commands whose preference reversed between replies on the first two draws. The same reversal held on both remaining draws at {b['replicated']} positions."]
    matches=[q for q in b["examples"] if q["replicated"]]
    if matches:
        r=max(matches,key=lambda q:q["strength"]);a,c=r["actions"]
        md+=["",f"One repeating case occurred with {Path(r['own']).stem} against {Path(r['foe']).stem} on turn {r['turn']} against {r['op']}.","",
             "| Opposing order | Allied order | Wins on first two / final two draws |","|---|---|---:|"]
        for j,cmd in enumerate(r["replies"]):
            for k in (a,c):
                y=np.array(r["scores"])[:,j,k]
                md.append(f"| {cmd} | {r['orders'][k]} | {y[:2].sum():g}/2, {y[2:].sum():g}/2 |")
    if v["screen"]:md+=["",f"The promoted model scored {v['screen']['weighted_score']:.2%} in the frozen 640-game league."]
    else:md+=["","Neither candidate gained the one point required for frozen league promotion."]
    if v["confirmation"]:md+=["",f"The 1,280-game independent confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Source cells and archived label lookup](inputs.json) · [Exact training teams and native fours](../sketch5-mb-joint-payoff/matrix.json) · [Every natural outcome](natural.json) · [Validation team matrix and scores](selection.json) · [Frozen league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)"]
    (source.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","select","screen","report"));p.add_argument("--jobs",type=int,default=20)
    a=p.parse_args();data.init()
    if a.stage=="fit":fit()
    elif a.stage=="select":select(a.jobs)
    elif a.stage=="report":report()
    else:
        arm=data.read(source.OUT/"selection.json")["selected"]
        with patch.object(evaluation,"OUT",source.OUT),patch.object(evaluation,"ARM",arm),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
            evaluation.screen(a.jobs)

