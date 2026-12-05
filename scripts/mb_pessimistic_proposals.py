"""Estimate public shortlist advantages with one cluster-bootstrap ensemble per seed."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

import train_mb_champion_proposal_coverage as fit

parent=fit.study
s,data,league=fit.s,fit.data,fit.league
NAME="sketch5-mb-pessimistic-proposals"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
MEAN,LOW="bootstrappedpairmean","pessimisticpairvalue"
ARMS=(parent.BASE,parent.COVER,MEAN,LOW)
BOOT=48


def lock():
    ref=data.read(parent.OUT/"inputs.json")
    prev=data.read(s.OUT/"inputs.json");pool=prev["validation_teams"]
    old=(prev["cases"],prev["matrix"],ref["cases"],ref["matrix"],data.read(parent.recent.OUT/"inputs.json")["matrix"],
         data.read(parent.incumbent.study.OUT/"inputs.json")["matrix"],data.read(parent.incumbent.study.OUT/"inputs.json")["cases"],
         data.read(parent.parent.OUT/"native-order-lock.json")["matrix"],data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix())
    used={tuple(sorted((r["own"],r["foe"]))) for group in old for r in group}
    rng=np.random.default_rng(88532751);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist();k=tuple(sorted((a,b)))
            if k not in used:break
        else:raise ValueError("insufficient new team pairs")
        used.add(k)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(ref["matrix"][2*i+d],own=own,foe=foe,sim=1831550000+37*i+d))
    refs=[Path(__file__),OUT/"protocol.md",parent.OUT/"inputs.json",league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def design(frame,prior):
    phi=fit.features(frame,prior).astype(float)
    xy=np.array(fit.SUBSETS)
    # Distance to the two incumbent options and their preservation in this pair.
    commands=frame["pairs"];old=commands[:2]
    dist=(commands[:,None]!=old[None]).sum(-1).min(1)
    added=(xy>=2).sum(1)
    local=np.column_stack((phi,added*.5,dist[xy].mean(1),dist[xy].max(1),np.all(xy>=2,axis=1)))
    return local-local[0]


def train(seed):
    rows=[r for r in data.read(parent.OUT/"boards.json") if r["board"] and not r["validation"]]
    ret={(r["index"],r["draw"]):r["scores"] for r in data.read(parent.OUT/"returns.json")["rows"]}
    inp=[];targets=[]
    for r in rows:
        b=data.load_gzip(parent.rootfile(r["index"]))["board"]
        x=design(b["frame"],b["prior"])
        y=fit.rewards(np.array([ret[r["index"],d] for d in range(4)]))[1]
        inp.append(x);targets.append(y-y[0])
    x=np.stack(inp);y=np.stack(targets)
    scale=np.sqrt((x*x).mean((0,1))).clip(.10,None)
    x=(x/scale).clip(-6,6)
    xx=np.einsum("bad,bae->bde",x,x)/x.shape[1]
    xy=np.einsum("bad,ba->bd",x,y)/x.shape[1]
    rng=np.random.default_rng(392701+seed);betas=[]
    for _ in range(BOOT):
        # Bootstrap complete matchup boards. All fifteen correlated labels share the same weight.
        w=rng.exponential(size=len(rows))
        for op in parent.CHAMPIONS:
            gp=np.array([r["op"]==op for r in rows]);w[gp]*=.5/w[gp].sum()
        lhs=np.einsum("b,bde->de",w,xx)+.18*np.eye(x.shape[-1])
        rhs=w@xy
        betas.append(np.linalg.solve(lhs,rhs))
    dest=OUT/"models"/f"{seed}.json"
    league.write_locked(dest,dict(seed=seed,scale=scale.tolist(),beta=np.stack(betas).tolist(),boards=len(rows)))


@lru_cache(maxsize=4)
def model(seed):
    p=data.read(OUT/"models"/f"{seed}.json")
    assert p["seed"]==seed and len(p["beta"])==BOOT
    return np.asarray(p["scale"]),np.asarray(p["beta"])


def predict(frame,prior,seed,arm):
    scale,beta=model(seed)
    values=(design(frame,prior)/scale).clip(-6,6)@beta.T
    assert np.all(values[0]==0.)
    z=values.mean(1) if arm==MEAN else np.quantile(values,.1,axis=1)
    return int(z.argmax())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","fit"));p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    else:s.old.exp.pool(train,list(data.SEEDS),a.jobs)

