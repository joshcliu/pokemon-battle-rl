"""Use counterfactual terminal returns to choose mandatory replacement orders."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import mb_replacement_policy as study
import mb_partner_proposals as evaluation
import train_mb_joint_payoff as payoff

data,league,cross=study.data,study.league,study.cross
ARMS=("reserveleaf","reservereturn")
TITLES=("Frozen post-entry value","Terminal-return replacement critic")


def static(board,s):
    z=board["board"]@study.ei.leaf_value(s,2)
    v=1/(1+np.exp(-np.clip(z,-25,25)))
    return v-v[0]+.025*np.asarray(board["prior"])


def design(b,s):
    a,c=b["embeddings"][s].astype(float)
    x=np.column_stack((a+c,a*c,b["board"],b["tactics"],b["prior"],static(b,s)))
    return x-x[0]


def records():
    rows=[]
    for r in data.read(study.OUT/"matrix.json"):
        if r["board"] is None:continue
        b=study.root(r["index"],r["rep"])["picked"]
        runs=[data.read(study.endpath(r["index"],r["rep"],d)) for d in range(study.DRAWS)]
        assert all((g["digest"],g["orders"],g["draw"])==(b["digest"],b["orders"],d) for d,g in enumerate(runs))
        y=np.asarray([g["scores"] for g in runs]);assert np.isin(y,[0.,.5,1.]).all()
        rows.append((r,b,y))
    return rows


def model_fit(rows,s):
    rng=np.random.default_rng(79228871+s);groups={}
    for r,b,y in rows:
        if r["validation"]:continue
        target=y.mean(0)-y[:,0].mean()-static(b,s)
        groups.setdefault(r["op"],{}).setdefault(r["index"],[]).append((design(b,s)[1:],target[1:]))
    weights=data.read(league.OUT/"weights.json")["weights"];ensemble=[]
    for _ in range(4):
        xs=[];ys=[];ws=[]
        for op,w in weights.items():
            cases=groups[op];keys=sorted(cases)
            for i in rng.choice(keys,len(keys),replace=True):
                for x,y in cases[i]:
                    xs.append(x);ys.append(y);ws.extend([w/(len(keys)*len(cases[i])*len(y))]*len(y))
        x=np.vstack(xs);y=np.concatenate(ys);w=np.asarray(ws);assert np.isclose(w.sum(),1)
        scale=np.sqrt(w@(x*x)).clip(.035);z=x/scale;ridge=.70
        coef=np.linalg.solve((z.T*w)@z+ridge*np.eye(z.shape[1]),z.T@(w*y))
        ensemble.append((coef/scale).tolist())
    return dict(ensemble=ensemble,seed=s,bound=.20,ridge=ridge)


def choose(arm,b,s,model=None):
    score=static(b,s)
    if arm==ARMS[1]:
        predictions=(design(b,s)@np.asarray(model["ensemble"]).T).clip(-model["bound"],model["bound"])
        score=score+predictions.mean(1)-.5*predictions.std(1)
    return int(np.flatnonzero(score>=score.max()-1e-10)[0])


def fit():
    sources=[Path(__file__),Path(payoff.__file__),study.OUT/"inputs.json",study.OUT/"matrix.json"]
    if (study.OUT/"worker-recovery.json").exists():sources.append(study.OUT/"worker-recovery.json")
    league.write_locked(study.OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in sources})
    rows=records();models={}
    for s in data.SEEDS:
        models[s]=model_fit(rows,s);league.write_locked(study.OUT/f"replacement-{s}.json",models[s])
    held=[];n=0
    for r,b,y in rows:
        n+=y.size
        if not r["validation"]:continue
        s=r["seed"];ks=[choose(a,b,s,models[s]) for a in ARMS]
        g=y.mean(0)
        # Split the four independent draws in every possible balanced way. The first
        # two select an order, and the remaining two evaluate the same choice.
        estimates=[]
        import itertools
        for first in itertools.combinations(range(study.DRAWS),2):
            test=[i for i in range(study.DRAWS) if i not in first]
            k=int(y[list(first)].mean(0).argmax())
            estimates.append((y[test,k]-y[test,0]).mean())
        held.append(dict(index=r["index"],op=r["op"],orders=b["orders"],choices=ks,
                         scores=y.tolist(),v=[g[ks[0]]-g[0],g[ks[1]]-g[0],g[ks[1]]-g[ks[0]],np.mean(estimates)]))
    weights=data.read(league.OUT/"weights.json")["weights"];avg=np.zeros(4);boot=np.zeros((20000,4));rng=np.random.default_rng(72424111)
    for op,w in weights.items():
        x=np.array([r["v"] for r in held if r["op"]==op]);assert len(x)
        avg+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    metrics={k:dict(mean=avg[j],interval=np.quantile(boot[:,j],[.025,.975]).tolist())
        for j,k in enumerate(("leaf","trained","trained_minus_leaf","same_board_new_draws"))}
    league.write_locked(study.OUT/"branches.json",dict(terminal_games=n,fit_boards=len(rows)-len(held),
                    held_boards=len(held),metrics=metrics,held=held))
    print(len(rows)-len(held),len(held),n,metrics,flush=True)


@functools.lru_cache(maxsize=4)
def model(s):return data.read(study.OUT/f"replacement-{s}.json")


def policy(arm,s,own,foe,audit=None):
    actor=cross.incumbent.policy(s,own,foe,"modalreply")
    def act(m,view,raw):
        if not any(view.force_switch):return actor(m,view,raw)
        def plan(*args):
            original=data.ORIGINAL_PLANNER(*args)
            options=study.offers(*args[:4])
            if options is None:return original
            actions,prior=options;assert actions[0]==original["action"]
            features=study.features(view,actions)
            if features is None:return original
            board,tactics=features;b=dict(board=board,tactics=tactics,prior=prior)
            if arm==ARMS[1]:b["embeddings"]={s:cross.embedding.semantic(s,raw,actions)}
            k=choose(arm,b,s,model(s) if arm==ARMS[1] else None)
            if audit is not None:audit["eligible"]+=1;audit["changed"]+=int(k!=0)
            return dict(original,action=actions[k])
        with patch.object(league,"plan",plan):return actor(m,view,raw)
    return act


# The two studies use the exact same 128-game selection panel and promotion rule.
def trial(task):
    with patch.object(payoff,"study",study),patch.object(payoff,"ARMS",ARMS),patch.object(payoff,"policy",policy):
        payoff.trial(task)


def select(jobs):
    with patch.object(payoff,"study",study),patch.object(payoff,"ARMS",ARMS),patch.object(payoff,"trial",trial),patch.object(study,"pool",study.shared.pool,create=True):
        payoff.select(jobs)


def version(arm,s):
    refs=[study.OUT/"fit-inputs.json",study.OUT/"selection.json",cross.incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    if arm==ARMS[1]:refs.append(study.OUT/f"replacement-{s}.json")
    p=study.OUT/"versions"/f"{arm}-{s}.json";league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs});return p


def play(job):
    with patch.object(payoff,"study",study),patch.object(payoff,"policy",policy):payoff.play(job)


def report():
    assert all(int((study.RUN/f"{k}.status").read_text())==0 for k in ("smoke","roots","endings_verified","fit","select","screen"))
    b=data.read(study.OUT/"branches.json");s=data.read(study.OUT/"selection.json");v=data.read(study.OUT/"verified.json")
    matrix=data.read(study.OUT/"matrix.json");changes=np.sum([r["changed"] for r in s["fixtures"]],axis=0)
    counts=np.sum([r["eligible"] for r in s["fixtures"]],axis=0)
    md=["# Learning the mandatory replacement after a knockout","",
       f"The incumbent encountered {sum(r['eligible'] for r in matrix):,} meaningful replacement decisions across {len(matrix)} fresh games. One decision per eligible game supplied {b['fit_boards']} fitting and {b['held_boards']} separate validation positions. Four independent draws per legal candidate produced {b['terminal_games']:,} terminal outcomes.",
       "","| Full-game validation policy | Weighted win rate | Change from incumbent, points [paired 95%] | Changed / eligible |",
       "|---|---:|---:|---:|",f"| Frozen incumbent | {s['scores']['incumbent']:.2%} | Reference | — |"]
    for j,(arm,title,key) in enumerate(zip(ARMS,TITLES,("average","conditional"),strict=True)):
        z=s["paired"][key];lo,hi=z["interval"]
        md.append(f"| {title} | {s['scores'][arm]:.2%} | {100*z['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {changes[j]}/{counts[j]} |")
    md+=["","| On held-out replacement positions | Terminal gain, points [paired 95%] |","|---|---:|"]
    for key,label in (("leaf",TITLES[0]),("trained",TITLES[1]),("trained_minus_leaf","Learned minus frozen"),("same_board_new_draws","Choose on two draws and test on two fresh draws")):
        z=b["metrics"][key];lo,hi=z["interval"];md.append(f"| {label} | {100*z['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    md+=["","The frozen value scored the projected board immediately after sending each reserve in. The learned critic used measured differences in terminal wins, transformer representations and public matchup features. Every ordinary battle action and the native BC preview came from the incumbent."]
    if v["screen"]:md+=["",f"The promoted policy scored {v['screen']['weighted_score']:.2%} on the 640-game frozen league."]
    else:md+=["","Neither replacement policy gained the one point required for promotion on 128 paired validation games."]
    if v["confirmation"]:md+=["",f"The separate 1,280-game confirmation score was {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact training and validation teams, native fours, and replacement options](matrix.json) · [Paired validation games](selection.json) · [Exact league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Branch outcomes](branches.json) · [Verified league result](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","select","screen","report"));p.add_argument("--jobs",type=int,default=22)
    a=p.parse_args();data.init()
    if a.stage=="fit":fit()
    elif a.stage=="select":select(a.jobs)
    elif a.stage=="report":report()
    else:
        arm=data.read(study.OUT/"selection.json")["selected"]
        with patch.object(evaluation,"OUT",study.OUT),patch.object(evaluation,"ARM",arm),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
            evaluation.screen(a.jobs)

