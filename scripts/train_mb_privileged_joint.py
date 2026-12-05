"""Distill a privileged planner's action-value improvements into a public joint policy."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

import analyze_mb_joint_identifiability as ident
import mb_privileged_joint_data as study

data=study.data
SCALES=(0.,.5,1.,1.5)


def design(semantics,forecast,actions):
    a,b=np.asarray(semantics,dtype=float)
    shared=np.column_stack((a+b,forecast))
    shared-=shared.mean(0)
    proj,dim,_=ident.design(actions)
    pair=np.column_stack((a*b,np.abs(a-b)))
    pair=pair-proj@pair if dim else np.zeros_like(pair)
    return shared,pair,dim


def bank(seed):
    meta=data.read(study.OUT/"data.json");rows=[];games=[]
    seen=set()
    for fixture in meta["fixtures"]:
        p=study.filename(fixture,fixture["route"])
        assert study.league.v1.filehash(p)==fixture["sha256"]
        g=data.load_gzip(p)
        games.append(fixture)
        for s in g["rows"]:
            # Include execution path and simulator outcomes once when the two roll-ins still agree.
            slug=(g["index"],s["digest"],s["actual"],tuple(map(tuple,s["actions"])),
                  tuple(np.round(s["public"],9)),tuple(np.round(s["teacher"],9)))
            if slug in seen:continue
            seen.add(slug)
            u,i,dim=design(s["semantics"][seed],s["forecast"],s["actions"])
            rows.append(dict(index=g["index"],held=g["validation"],op=g["op"],route=g["route"],seed=g["seed"],
                u=u,i=i,dim=dim,base=s["public"],teacher=s["teacher"],digest=s["digest"],request=s["request"],
                actions=s["actions"]))
    return rows,games


def weights(groups,rows,seed):
    w=data.read(study.league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(287991+seed);sample=Counter()
    opids={op:sorted({r["index"] for r in groups if r["op"]==op}) for op in w}
    for op,ids in opids.items():sample.update(rng.choice(ids,len(ids)).tolist())
    counts=Counter(r["index"] for r in rows)
    return np.asarray([w[r["op"]]*sample[r["index"]]/len(opids[r["op"]])/counts[r["index"]] if r["index"] in sample else 0 for r in rows])


def ridge(design,target,ws):
    x=np.concatenate(design);y=np.concatenate(target)
    w=np.concatenate([np.full(len(a),v/len(a)) for a,v in zip(design,ws,strict=True)])
    w/=w.sum()
    scale=np.sqrt(w@(x*x)).clip(.012,None)
    x=x/scale
    beta=np.linalg.solve((x.T*w)@x+.15*np.eye(x.shape[1]),x.T@(w*y))
    return dict(scale=scale.tolist(),beta=beta.tolist())


def predict(x,state):return (x/np.asarray(state["scale"]))@np.asarray(state["beta"])


def fit(rows,groups,seed):
    ws=weights(groups,rows,seed)
    keep=ws>0;rows=[r for r,k in zip(rows,keep,strict=True) if k];ws=ws[keep]
    targets=[]
    for r in rows:
        y=r["teacher"]-r["base"];targets.append(y-y.mean())
    shared=ridge([r["u"] for r in rows],targets,ws)
    full=[j for j,r in enumerate(rows) if r["dim"]>0]
    assert full
    interaction=ridge([rows[j]["i"] for j in full],
        [targets[j]-predict(rows[j]["u"],shared) for j in full],ws[full])
    return dict(shared=shared,interaction=interaction)


def choose(base,u,i,state,arm):
    delta=predict(u,state["shared"])
    if arm=="teacherpair":delta+=predict(i,state["interaction"])
    result=base+np.clip(state["multiplier"]*delta,-.12,.12)
    parent=int(np.argmax(base))
    return parent if result[parent]>=result.max()-1e-9 else int(result.argmax())


def evaluate(rows,state,arm):
    group=defaultdict(list)
    for r in rows:
        base=r["base"];teacher=r["teacher"];parent=int(np.argmax(base))
        picked=choose(base,r["u"],r["i"],state,arm)
        group[r["op"],r["index"]].append([teacher[picked]-teacher[parent],float(picked!=parent),
               float(teacher.max()-teacher[parent]),float(picked==int(teacher.argmax()))])
    w=data.read(study.league.OUT/"weights.json")["weights"]
    result=np.zeros(4);boot=np.zeros((20000,4));rng=np.random.default_rng(732001)
    for op,weight in w.items():
        ps=np.asarray([np.mean(v,0) for (o,k),v in group.items() if o==op]);assert len(ps)>0
        result+=weight*ps.mean(0);boot+=weight*ps[rng.integers(0,len(ps),(len(boot),len(ps)))].mean(1)
    return dict(improvement=result[0],change_rate=result[1],teacher_advantage_available=result[2],
                teacher_agreement=result[3],paired_95=np.quantile(boot[:,0],[.025,.975]).tolist())


def filename(s):return study.OUT/f"fit-{s}.json"


def train(s):
    rows,games=bank(s)
    fixtures=study.gate.selected();training=[r for r in fixtures if not r["validation"]]
    rng=np.random.default_rng(278173+s);inner=set()
    for op in study.league.OPPONENTS:
        ids=[r["index"] for r in training if r["op"]==op]
        inner.update(rng.choice(ids,max(3,len(ids)//5),replace=False).tolist())
    sub=[r for r in training if r["index"] not in inner]
    model=fit([r for r in rows if not r["held"]],sub,s)
    test=[r for r in rows if r["index"] in inner and r["route"]=="public"]
    score=[]
    for scale in SCALES:
        model["multiplier"]=scale
        score.append(float(np.mean([evaluate(test,model,a)["improvement"] for a in study.ARMS])))
    selected=SCALES[int(np.argmax(score))]
    final=fit([r for r in rows if not r["held"]],training,s)
    final["multiplier"]=selected
    held=[r for r in rows if r["held"] and r["route"]=="public"]
    assert {r["seed"] for r in held}==set(data.SEEDS)
    validation={a:evaluate(held,final,a) for a in study.ARMS}
    # Evaluate all models on the same held-out roots here; full-game testing pairs each seed with its own model.
    study.league.v1.save(filename(s),dict(seed=s,model=final,tuning_scores=score,inner=sorted(inner),validation=validation,
        fitting_rows=sum(not r["held"] for r in rows),fitting_cycle_rows=sum(not r["held"] and r["dim"]>0 for r in rows),
        evaluation_rows=len(held),evaluation_cycle_rows=sum(r["dim"]>0 for r in held)))
    print(s,selected,validation,flush=True)


def decision():
    weights=data.read(study.league.OUT/"weights.json")["weights"]
    games=data.read(study.OUT/"data.json")["fixtures"]
    groups=defaultdict(dict)
    for r in games:
        if r["validation"]:groups[r["op"],r["index"]][r["route"]]=(r["reward"]+1)/2
    estimate=np.zeros(2);boot=np.zeros((20000,2));rng=np.random.default_rng(54014)
    for op,w in weights.items():
        ps=np.asarray([[p["public"],p["teacher"]] for (o,i),p in groups.items() if o==op])
        estimate+=w*ps.mean(0);boot+=w*ps[rng.integers(0,len(ps),(len(boot),len(ps)))].mean(1)
    fitted=[data.read(filename(s)) for s in data.SEEDS]
    gains={a:float(np.mean([p["validation"][a]["improvement"] for p in fitted])) for a in study.ARMS}
    promoted=[a for a in study.ARMS if estimate[1]>estimate[0] and gains[a]>=.001]
    study.league.v1.save(study.OUT/"selection.json",dict(scores=estimate.tolist(),teacher_delta=float(estimate[1]-estimate[0]),
        teacher_paired_95=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist(),gains=gains,promoted=promoted))
    print(estimate,gains,promoted,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","select"));ap.add_argument("--seed",type=int,choices=data.SEEDS)
    args=ap.parse_args();data.init()
    refs=(Path(__file__),study.OUT/"inputs.json",study.OUT/"data.json")
    study.league.write_locked(study.OUT/"fit-inputs.json",{str(p.relative_to(data.ROOT)):study.league.v1.filehash(p) for p in refs})
    if args.stage=="fit":train(args.seed)
    else:decision()

