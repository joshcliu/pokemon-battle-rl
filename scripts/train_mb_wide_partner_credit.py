"""Fit paired terminal preferences for the allied move main effects and partner interaction."""
import argparse
import functools
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import mb_wide_partner_data as study
import train_mb_crossed_allies as original
import train_mb_joint_payoff as payoff

data,league,exp=study.data,study.league,study.exp
TEMP=.08
BOUND=1.5
RIDGE=.06
STRENGTHS=(0.,.25,.5,1.,2.)
PAIRS=np.triu_indices(4,1)


def components(embedding,orders,scores,world):
    main,partner=original.design(embedding,orders,scores)
    # Project simulated consequences onto the same two independent ally effects and the crossed term.
    world_main,world_partner=original.effects(world)
    return np.concatenate([main,world_main],1),np.concatenate([partner,world_partner],1)


def training_rows():
    records=data.read(study.OUT/"boards.json")["rows"]
    outcomes={r["index"]:r for r in data.read(study.OUT/"outcomes.json")["rows"]}
    result=[]
    for r in records:
        b=study.root(r["index"])["boards"][r["key"]]
        g=outcomes[r["index"]]
        assert g["key"]==r["key"] and b["digest"]==r["digest"]
        result.append(dict(**r,board=b,ys=np.array(g["outcomes"],float)))
    return result


def held_rows():
    source=exp.actor.study
    bank=data.read(exp.actor.breadth.base.source.OUT/"natural.json")["outcomes"]
    result=[]
    for fixture in data.read(source.OUT/"matrix.json"):
        if not fixture["validation"]:continue
        r=source.root(fixture["index"])
        for k,b in r["boards"].items():
            result.append(dict(index=r["index"],key=k,op=r["op"],seed=r["seed"],own=r["own"],foe=r["foe"],
                          lineup=r["lineup"],opp_lineup=r["opp_lineup"],board=b,ys=np.array(bank[f"{r['index']}-{k}"],float)))
    assert len(result)==64
    return result


def design(b,seed,joint):
    main,partner=components(b["embeddings"][seed],b["orders"],b["scores"],b["world_features"])
    return np.column_stack((main,partner)) if joint else main


def preferences(r,seed,joint,draws):
    b=r["board"];y=r["ys"][:draws]
    x=design(b,seed,joint)
    scores=np.asarray(b["scores"],float)
    base=(scores-scores.max())/TEMP
    i,j=PAIRS
    difference=y[:,i]-y[:,j]
    # A matched draw contributes only to comparisons it can distinguish. Draw-credit differences count proportionally.
    plus=np.maximum(difference,0).mean(0);minus=np.maximum(-difference,0).mean(0)
    return dict(index=r["index"],op=r["op"],x=x,base=base,q=y.mean(0),plus=plus,minus=minus)


def folds(records):
    splits={}
    for op in study.CHAMPIONS:
        group=sorted((r["index"] for r in records if r["op"]==op),key=lambda i:study.ranking("calibration",i))
        splits.update({idx:k%5 for k,idx in enumerate(group)})
    return splits


def fit(records,seed):
    groups={op:sorted((r["index"] for r in records if r["op"]==op)) for op in study.CHAMPIONS}
    weights={}
    for op,idx in groups.items():
        # All fixtures contribute. The deterministic Bayesian bootstrap is shared between the two actor heads.
        z=np.array([-np.log((int.from_bytes(study.ranking("weight",seed,i)[:6],"big")+.5)/2**48) for i in idx])
        weights.update({i:w for i,w in zip(idx,z/(2*z.sum()),strict=True)})
    w=np.array([weights[r["index"]] for r in records])
    x=np.stack([r["x"] for r in records]);b=np.stack([r["base"] for r in records])
    i,j=PAIRS
    diff=x[:,i]-x[:,j]
    scale=np.sqrt(np.einsum("b,bkd->d",w,diff*diff)/len(i)).clip(.025)
    z=torch.from_numpy(diff/scale)
    base=torch.from_numpy(b[:,i]-b[:,j])
    plus=torch.as_tensor(np.stack([r["plus"] for r in records])*w[:,None])
    minus=torch.as_tensor(np.stack([r["minus"] for r in records])*w[:,None])
    denom=(plus+minus).sum();assert denom>0
    theta=torch.zeros(z.shape[-1],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([theta],lr=1.,max_iter=64,line_search_fn="strong_wolfe",tolerance_grad=1e-9)
    def objective():
        opt.zero_grad()
        logits=base+z@theta
        loss=((plus*F.softplus(-logits)+minus*F.softplus(logits)).sum()/denom
              +.5*RIDGE*theta.square().sum())
        loss.backward()
        return loss
    opt.step(objective)
    assert torch.isfinite(theta).all()
    return (theta.detach().numpy()/scale).tolist()


def choose(x,base,coef,strength):
    delta=x@np.asarray(coef)
    centered=delta-delta.mean()
    # A common factor preserves additivity in the control.
    delta=centered*min(strength,BOUND/max(abs(centered).max(),1e-10))
    z=base+delta
    return 0 if z[0]>=z.max()-1e-9 else int(z.argmax())


def fit_one(task):
    seed,arm=task
    dest=study.OUT/"models"/f"{arm}-{seed}.json"
    if dest.exists():return
    joint=arm.endswith("joint");wide=arm.startswith("wide")
    rows=[r for r in training_rows() if wide or r["draws"]==8]
    draws=2 if wide else 8
    assert len(rows)*draws*4==4096
    records=[preferences(r,seed,joint,draws) for r in rows]
    splits=folds(records);held=[]
    for f in range(5):
        coef=fit([r for r in records if splits[r["index"]]!=f],seed)
        for r in records:
            if splits[r["index"]]!=f:continue
            choices=[choose(r["x"],r["base"],coef,scale) for scale in STRENGTHS]
            held.append(dict(index=r["index"],op=r["op"],fold=f,v=(r["q"][choices]-r["q"][0]).tolist(),choices=choices))
    gain=np.mean([np.mean([r["v"] for r in held if r["op"]==op],0) for op in study.CHAMPIONS],0)
    strength=STRENGTHS[np.flatnonzero(gain>=max(gain)-1e-12)[0]]
    coef=fit(records,seed)
    league.write_locked(dest,dict(arm=arm,seed=seed,boards=len(rows),terminal=4096,temperature=TEMP,bound=BOUND,
       ridge=RIDGE,strength=strength,scales=STRENGTHS,oof_gain=gain.tolist(),calibration=held,coef=coef))
    print(arm,seed,"strength",strength,"training OOF",gain.tolist(),flush=True)


@functools.lru_cache(maxsize=16)
def model(arm,seed):return data.read(study.OUT/"models"/f"{arm}-{seed}.json")


def validate():
    tests=[]
    for r in held_rows():
        s,b=r["seed"],r["board"];rows=[]
        base=np.asarray(b["scores"],float);base=(base-base.max())/TEMP
        for a in study.ARMS:
            m=model(a,s);x=design(b,s,a.endswith("joint"))
            rows.append(choose(x,base,m["coef"],m["strength"]))
        q=r["ys"].mean(0)
        tests.append(dict(**{k:v for k,v in r.items() if k not in ("board","ys")},q=q.tolist(),orders=b["orders"],
                          picks=rows,v=(q[rows]-q[0]).tolist()))
    metrics=dict(zip(study.ARMS,payoff.paired(tests),strict=True))
    league.write_locked(study.OUT/"branches.json",dict(metrics=metrics,rows=tests))
    print("64 held positions",metrics,flush=True)


def run(jobs):
    refs=[Path(__file__),Path(original.__file__),study.OUT/"inputs.json",study.OUT/"boards.json",study.OUT/"outcomes.json",
          exp.actor.breadth.base.source.OUT/"natural.json"]
    league.write_locked(study.OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    exp.pool(fit_one,[(s,a) for s in data.SEEDS for a in study.ARMS],jobs)
    validate()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=8);a=p.parse_args()
    data.init();run(a.jobs)

