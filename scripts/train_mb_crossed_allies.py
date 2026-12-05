"""Fit terminal-return corrections to the frozen joint search on complete crossed orders."""
import argparse
import itertools
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mb_crossed_allies as study

data, league = study.data, study.league
incumbent = study.incumbent
reference = incumbent.reference
ARMS = study.ARMS
RIDGE = .65
BOUND = .10
SIGN = np.array([1.,-1.,-1.,1.])
SUPPORT = {"fakeout","tailwind","trickroom","followme","ragepowder","helpinghand","spore",
           "yawn","wideguard","quickguard","icywind","electroweb","willowisp","thunderwave"}
GUARD = {"protect","detect","spikyshield","kingsshield","silktrap","banefulbunker","burningbulwark"}


def move_type(part):
    words = part.strip().lower().split()
    name = words[1] if len(words) > 1 else ""
    target = next((w for w in words[2:] if w in ("-2","-1","1","2")), "")
    return np.array([words[0]=="switch", name in GUARD, name in SUPPORT,
                     words[0]=="move" and name not in GUARD|SUPPORT,
                     target in ("-1","-2"), target=="1", target=="2", "mega" in words],float)


def effects(x):
    """Remove the grand mean; orthogonally project onto additive and interaction contrasts."""
    x = np.asarray(x,dtype=np.float64)
    pure = SIGN[:,None] * (SIGN @ x)[None,:] / 4
    return x-x.mean(0)-pure, pure


def design(embedding, commands, base):
    a,b = embedding.astype(np.float64)
    left,right = zip(*(s.split(",") for s in commands),strict=True)
    l = np.asarray([move_type(p) for p in left])
    r = np.asarray([move_type(p) for p in right])
    base = np.asarray(base)[:,None]
    shared,_ = effects(np.column_stack([a+b,l+r,base]))
    # Symmetric conjunctions learn both interchangeable partner roles while retaining named targets.
    conjunction = l[:,:,None]*r[:,None,:]+r[:,:,None]*l[:,None,:]
    upper = np.triu_indices(l.shape[1])
    _,interaction = effects(np.column_stack([a*b,conjunction[:,upper[0],upper[1]],base]))
    return shared,interaction


def dataset():
    rows = []
    for fixture in study.fixtures():
        i = fixture["index"]
        record = study.root(i)
        for key,b in record["boards"].items():
            outcomes = []
            for draw in range(study.DRAWS):
                run = data.read(study.ending_file(i,key,draw))
                assert (run["draw"],run["index"],run["key"],run["digest"],run["orders"]) == (
                    draw,i,key,b["digest"],b["orders"])
                outcomes.append(run["scores"])
            y = np.array(outcomes)
            assert y.shape==(study.DRAWS,4) and np.isin(y,[0,.5,1]).all()
            rows.append(dict(**fixture,key=key,board=b,outcomes=y))
    return rows


def coefficients(x,y,weights):
    scale = np.maximum(np.sqrt(weights @ (x*x)),.015)
    z = x/scale
    theta = np.linalg.solve((z.T*weights)@z + RIDGE*np.eye(z.shape[1]), z.T@(weights*y))
    return dict(scale=scale.tolist(),theta=theta.tolist())


def train(rows,seed):
    # Each eligible fitting matchup has equal weight within opponent; duplicated sampling
    # of the same rectangle gets no additional weight or independently bootstrapped copy.
    groups = []
    for op in league.OPPONENTS[-2:]:
        sub = {}
        for row in rows:
            if not row["validation"] and row["op"] == op:
                sub.setdefault(row["index"],[]).append(row)
        assert sub
        groups.append(sub)
    x = [[],[]]; y = [[],[]];weights = []
    for group in groups:
        for cases in group.values():
            for row in cases:
                b = row["board"]
                feats = design(b["embeddings"][seed],b["orders"],b["scores"])
                residual = row["outcomes"].mean(0) - b["scores"]
                targets = effects(residual[:,None])
                for j in range(2):
                    x[j].extend(feats[j]);y[j].extend(targets[j].ravel())
                weights.extend([.5 / (4*len(group)*len(cases))]*4)
    w = np.array(weights)
    assert np.isclose(w.sum(),1.)
    return dict(seed=seed,ridge=RIDGE,bound=BOUND,
                shared=coefficients(np.array(x[0]),np.array(y[0]),w),
                interaction=coefficients(np.array(x[1]),np.array(y[1]),w))


def choice(feats,base,model,joint):
    correction = np.zeros(4)
    for label,x in zip(("shared","interaction"),feats,strict=True):
        if label=="interaction" and not joint:
            break
        p = model[label]
        shift = (x / np.asarray(p["scale"])) @ np.asarray(p["theta"])
        # One scale across the four cells preserves exact additivity for the control.
        correction += shift * min(1.,model["bound"]/max(1.e-12,np.max(np.abs(shift))))
    scores = base + correction
    return 0 if scores[0] >= scores.max()-1.e-9 else int(scores.argmax())


def validation(rows, models):
    records = []
    for r in rows:
        if not r["validation"]:
            continue
        b,y,seed = r["board"],r["outcomes"],r["seed"]
        features = design(b["embeddings"][seed],b["orders"],b["scores"])
        picks = [0]+[choice(features,np.asarray(b["scores"]),models[seed],joint) for joint in (False,True)]
        # A rising/falling contrast must have the same sign in each independent half.
        halves = [t.mean(0).reshape(2,2) for t in np.split(y,2)]
        flips = []
        for axis in (0,1):
            d,e = [np.diff(t,axis=axis).ravel() for t in halves]
            flips.append([bool(d.prod()<0),bool(d.prod()<0 and (d*e>0).all())])
        records.append(dict(index=r["index"],op=r["op"],seed=seed,key=r["key"],
            request=b["request"],orders=b["orders"],strata=b["strata"],
            y=y.tolist(),picks=picks,scores=y.mean(0)[picks].tolist(),flips=flips))
    metrics = {}
    for name in ("all","targeted","random"):
        selected = [r for r in records if name=="all" or name in r["strata"]]
        rng = np.random.default_rng(79202478)
        estimate = np.zeros(3); boot = np.zeros((10000,3))
        for op in league.OPPONENTS[-2:]:
            group = {}
            for row in selected:
                if row["op"] != op:continue
                parent,add,pair = row["scores"]
                group.setdefault(row["index"],[]).append([add-parent,pair-parent,pair-add])
            z = np.asarray([np.mean(v,axis=0) for v in group.values()])
            assert len(z)
            estimate += .5*z.mean(0)
            boot += .5*z[rng.integers(len(z),size=(len(boot),len(z)))].mean(1)
        flips = np.asarray([r["flips"] for r in selected]).sum(axis=(0,1))
        metrics[name] = dict(boards=len(selected),first_half_reversals=int(flips[0]),same_reversals=int(flips[1]),
            choices_changed=[sum(r["picks"][j]!=0 for r in selected) for j in (1,2)],
            changed_by_interaction=sum(r["picks"][1]!=r["picks"][2] for r in selected),
            effects={label:dict(delta=estimate[j],paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
                for j,label in enumerate(("ally_minus_parent","pair_minus_parent","pair_minus_ally"))})
    return dict(metrics=metrics,records=records)


def fit():
    rows = dataset()
    models = {s:train(rows,s) for s in data.SEEDS}
    for seed,p in models.items():
        league.write_locked(study.OUT/f"heads-{seed}.json",p)
    val = validation(rows,models)
    league.write_locked(study.OUT/"validation.json",val)
    count = dict(fit=sum(not r["validation"] for r in rows),held=sum(r["validation"] for r in rows),
                 terminal=len(rows)*study.DRAWS*4,checksum=league.v1.filehash(study.OUT/"collection.json"))
    league.write_locked(study.OUT/"fit.json",count)
    print(count,val["metrics"]["all"],flush=True)


def policy(seed,own,foe,arm):
    base = incumbent.policy(seed,own,foe,"modalreply")
    model = data.read(study.OUT/f"heads-{seed}.json")
    def act(match,view,obs):
        def plan(*args):
            result = data.ORIGINAL_PLANNER(*args)
            if result["ids"] is None:return result
            actions = result["pairs"][result["ids"]].tolist()
            scores = result["values"] + result["gap"]
            options = study.alternatives(actions,scores,actions.index(result["action"]))
            if not options:return result
            _,ids = max(options,key=lambda o:o[0])
            cells = [actions[i] for i in ids]
            orders = [league.text_choice(view,a).removeprefix("/choose ") for a in cells]
            feats = design(study.embedding.semantic(seed,obs,cells),orders,scores[ids])
            k = choice(feats,scores[ids],model,arm==ARMS[1])
            return dict(result,action=cells[k])
        with patch.object(league,"plan",plan):
            return base(match,view,obs)
    return act


def version(arm,seed):
    refs = [Path(__file__),study.OUT/"inputs.json",study.OUT/"fit.json",study.OUT/f"heads-{seed}.json",
            incumbent.OUT/"versions"/f"modalreply-{seed}.json"]
    path = study.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(path,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return path


def play(job):
    arm,task = job
    if arm=="parent":return incumbent.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,own,foe,arm)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def evaluate(jobs):
    ev = incumbent.ev.evaluation
    def run(arm,panel):
        with patch.object(reference,"pair",SimpleNamespace(OUT=study.OUT)),patch.object(reference,"play",play),patch.object(reference,"version",version):
            reference.run(arm,panel,jobs)
    results = {}
    for arm in ARMS:
        run(arm,"screen")
        score = ev.verify(arm,"screen",640)
        score["against_incumbent"] = ev.compare(ev.label("modalreply"),ev.label(arm),"screen",list(data.SEEDS))
        confirm = None
        if score["weighted_score"] >= .70:
            run(arm,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):
                confirm = ev.verify(arm,"confirmation",1280)
        results[arm] = dict(screen=score,confirmation=confirm)
    diff = ev.compare(ev.label(ARMS[0]),ev.label(ARMS[1]),"screen",list(data.SEEDS))
    league.write_locked(study.OUT/"verified.json",dict(results=results,interaction_vs_additive=diff))
    print({a:r["screen"]["weighted_score"] for a,r in results.items()},flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("fit","screen"))
    ap.add_argument("--jobs",type=int,default=40)
    args = ap.parse_args()
    data.init()
    if args.stage=="fit":fit()
    else:evaluate(args.jobs)

