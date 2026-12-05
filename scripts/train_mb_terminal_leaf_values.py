"""Fit Monte Carlo leaf values through the planner's actual three-turn backup."""
import functools
from pathlib import Path
import numpy as np
import torch

import mb_terminal_leaf_values as study

data,league=study.data,study.league
SCALES=(0.,.25,.5,1.)
DEPTH=np.array(study.ei.CONFIGS[study.ei.MODE][2])


def bank():
    use={r["index"] for r in data.read(study.OUT/"features.json") if r["used"]}
    targets={r["index"]:r["scores"] for r in data.read(study.parent.OUT/"returns.json")["rows"]}
    rows=[]
    for r in data.read(study.parent.OUT/"boards.json"):
        if r["index"] not in use:continue
        p=data.load_gzip(study.path(r));assert p["digest"]==r["digest"]
        rows.append(dict(**r,packet=p,q=np.array(targets[r["index"]],float)))
    return rows


def checkpoint(arm,s):return study.OUT/"models"/f"{arm}-{s}.json"


@functools.lru_cache(maxsize=8)
def model(arm,s):return data.read(checkpoint(arm,s))


def predict(packet,m):
    x,z,t=packet["x"],packet["z"],packet["terminal"]
    n=len(m["coef"]);adjust=np.clip(x[...,:n]@np.asarray(m["coef"]),-3,3)
    base=1/(1+np.exp(-np.clip(z,-25,25)));new=1/(1+np.exp(-np.clip(z+adjust,-25,25)))
    return np.where(t>=0,t,base+m["mix"]*(new-base)).mean(0)


def estimate(rows,s,arm):
    ws=data.read(league.OUT/"weights.json")["weights"]
    w=np.array([-np.log((int.from_bytes(study.parent.key("leaf-boot",s,r["index"])[:6],"big")+.5)/2**48) for r in rows])
    for op,weight in ws.items():
        m=np.array([r["op"]==op for r in rows]);w[m]*=weight/w[m].sum()
    p=rows[0]["packet"];n=p["default_width"] if arm==study.LINEAR else p["x"].shape[-1]
    length=max(len(r["actions"]) for r in rows);sz=(len(rows),8,length,3)
    x=np.zeros((*sz,n),np.float32);z=np.zeros(sz,np.float32);term=np.ones(sz,np.float32);mask=np.zeros((len(rows),length),np.float32);y=np.zeros_like(mask)
    for i,r in enumerate(rows):
        p=r["packet"];na=len(r["actions"]);x[i,:,:na]=p["x"][...,:n];z[i,:,:na]=p["z"];term[i,:,:na]=p["terminal"]
        mask[i,:na]=1;y[i,:na]=r["q"][:4].mean(0)
    scale=np.sqrt(np.sum((x*x).mean((1,2,3))*w[:,None],axis=0)).clip(.125)
    xt=torch.from_numpy((x/scale).astype(np.float32));zt=torch.from_numpy(z);tt=torch.from_numpy(term)
    mask=torch.from_numpy(mask);yy=torch.from_numpy(y);weight=torch.tensor(w,dtype=torch.float32)
    h=torch.tensor(DEPTH,dtype=torch.float32);den=mask.sum(1)
    theta=torch.zeros(n,requires_grad=True)
    opt=torch.optim.LBFGS([theta],max_iter=35,line_search_fn="strong_wolfe",tolerance_grad=1e-7)
    def objective():
        opt.zero_grad()
        delta=(xt@theta).clamp(-3,3)
        value=torch.where(tt<0,torch.sigmoid(zt+delta),tt).mean(1)@h
        error=(value-yy)*mask
        mean=error.sum(1)/den
        relative=((error-mean[:,None]).square()*mask).sum(1)/den
        loss=(weight*(relative+.15*mean.square())).sum()+.003*theta.square().sum()
        loss.backward();return loss
    opt.step(objective)
    assert torch.isfinite(theta).all()
    return (theta.detach().numpy()/scale).tolist()


def avg(rows,vals):
    return sum(w*np.mean([v for r,v in zip(rows,vals,strict=True) if r["op"]==op],0) for op,w in data.read(league.OUT/"weights.json")["weights"].items())


def choices(r,coef):
    p=r["packet"];a=predict(p,dict(coef=coef,mix=0.))@DEPTH+p["gap"];b=predict(p,dict(coef=coef,mix=1.))@DEPTH+p["gap"]
    return [int((a+k*(b-a)).argmax()) for k in SCALES]


def fit(task):
    s,arm=task;rows=[r for r in bank() if not r["validation"]]
    folds={}
    for op in league.OPPONENTS:
        group=sorted((r["index"] for r in rows if r["op"]==op),key=lambda i:study.parent.key("leaf-fold",i))
        folds.update({i:j%5 for j,i in enumerate(group)})
    scores={}
    for j in range(5):
        coef=estimate([r for r in rows if folds[r["index"]]!=j],s,arm)
        for r in rows:
            if folds[r["index"]]==j:
                ids=choices(r,coef);q=r["q"][:4].mean(0);scores[r["index"]]=q[ids]-q[ids[0]]
    gain=avg(rows,[scores[r["index"]] for r in rows])
    scale=SCALES[np.flatnonzero(gain>=gain.max()-1e-12)[0]]
    league.write_locked(checkpoint(arm,s),dict(seed=s,arm=arm,mix=scale,coef=estimate(rows,s,arm),oof=gain.tolist(),boards=len(rows)))
    print(arm,s,scale,gain,flush=True)


def summarize():
    rows=bank();rng=np.random.default_rng(320625);result={}
    for held in (False,True):
        rr=[r for r in rows if r["validation"]==held]
        vals=[]
        for r in rr:
            packet=r["packet"];old=choices(r,[0.]*packet["default_width"])[0]
            y=r["q"][slice(None) if held else slice(4,6)].mean(0)
            v=[]
            for arm in (study.LINEAR,study.BENCH):
                m=model(arm,r["seed"]);pick=choices(r,m["coef"])[SCALES.index(m["mix"])]
                v.append(y[pick]-y[old])
            vals.append([*v,v[1]-v[0]])
        point=avg(rr,vals);boot=np.zeros((24000,3))
        for o,w in data.read(league.OUT/"weights.json")["weights"].items():
            x=np.array([v for r,v in zip(rr,vals,strict=True) if r["op"]==o])
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        result["held" if held else "fitting"]={k:dict(mean=float(point[i]),interval=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,k in enumerate(("linear","bench","extra"))}
    league.write_locked(study.OUT/"branches.json",result)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=4);a=p.parse_args();data.init()
    refs=[Path(__file__),study.OUT/"features.json",study.parent.OUT/"returns.json"]
    league.write_locked(study.OUT/"fitting.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    study.exp.pool(fit,[(s,arm) for s in data.SEEDS for arm in (study.LINEAR,study.BENCH)],a.jobs);summarize()

