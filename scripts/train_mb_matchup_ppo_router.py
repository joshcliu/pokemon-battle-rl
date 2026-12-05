"""Fit an opening contextual bandit to paired complete-match returns for two planners."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import mb_matchup_ppo_router as s

data,league,OUT,RUN=s.data,s.league,s.OUT,s.RUN
ARMS=(s.PPO,s.RIDGE)


def bank():
    rows=[]
    for r in data.read(OUT/"inputs.json")["training"]:
        a,b=[data.read(s.path(r,k,"training")) for k in (s.OLD,s.NEW)]
        assert all(a[k]==b[k] for k in (*r,"lineup","opp_lineup"))
        assert a["audit"]["context"]==b["audit"]["context"]
        rows.append(dict(**r,lineup=a["lineup"],opp_lineup=a["opp_lineup"],scores=[a["score"],b["score"]],x=a["audit"]["context"]))
    return rows


def fit(seed,rows):
    scores=np.asarray([r["scores"] for r in rows])
    raw=np.asarray([r["x"] for r in rows])
    pairs=np.asarray([r["index"] for r in rows])
    rng=np.random.default_rng(550021+seed)
    weights=rng.exponential(size=1+max(pairs))[pairs]
    op_weights=data.read(league.OUT/"weights.json")["weights"]
    for op,target in op_weights.items():
        ix=np.array([r["op"]==op for r in rows])
        weights[ix]*=target/weights[ix].sum()
    mean=weights@raw
    std=np.sqrt(weights@(raw-mean)**2).clip(.04)
    x=np.clip((raw-mean)/std,-3,3)
    x=np.column_stack([np.ones(len(rows)),x])
    y=scores[:,0]-scores[:,1]
    diag=np.diag([.001]+[.15]*(x.shape[1]-1))
    ridge=np.linalg.solve(x.T@(weights[:,None]*x)+diag,x.T@(weights*y))
    # Each row has both full-game returns. Marginalize the clipped surrogate over the binary route.
    tensor=torch.tensor(x,dtype=torch.float64)
    w=torch.tensor(weights*len(rows),dtype=torch.float64)
    payoff=torch.tensor(scores,dtype=torch.float64)
    parameter=torch.zeros(x.shape[1],dtype=torch.float64)
    parameter[0]=np.log(.35/.65)
    parameter.requires_grad_()
    optimizer=torch.optim.Adam([parameter],lr=.012,eps=1e-7)
    def policy(z):
        return torch.stack([z,torch.zeros_like(z)],1).log_softmax(1)
    anchor=policy(tensor@parameter).detach()
    curves=[]
    gen=torch.Generator().manual_seed(84281+seed)
    for update in range(4):
        ref=policy(tensor@parameter).detach()
        p=ref.exp()
        advantage=payoff-(p*payoff).sum(1,keepdim=True)
        for _ in range(4):
            for ix in torch.randperm(len(rows),generator=gen).split(64):
                lp=policy(tensor[ix]@parameter)
                ratio=(lp-ref[ix]).exp()
                clipped=torch.minimum(ratio*advantage[ix],ratio.clamp(.8,1.2)*advantage[ix])
                kl=(lp.exp()*(lp-anchor[ix])).sum(1)
                loss=(w[ix]*(-(p[ix]*clipped).sum(1)+.04*kl)).mean()+.025*parameter[1:].square().sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([parameter],1.,error_if_nonfinite=True)
                optimizer.step()
        with torch.no_grad():
            lp=policy(tensor@parameter)
            curves.append(dict(update=update+1,older_fraction=float(weights@(lp[:,0]>lp[:,1]).numpy()),
                       expected_return=float((w*(lp.exp()*payoff).sum(1)).mean())))
    league.write_locked(OUT/f"model-{seed}.json",dict(seed=seed,mean=mean.tolist(),std=std.tolist(),
            coefficients={s.PPO:parameter.detach().numpy().tolist(),s.RIDGE:ridge.tolist()},curves=curves))


@lru_cache(maxsize=4)
def model(seed):return data.read(OUT/f"model-{seed}.json")


def route(seed,arm,raw):
    m=model(seed)
    x=np.clip((np.asarray(raw)-m["mean"])/m["std"],-3,3)
    coef=np.asarray(m["coefficients"][arm])
    return 0 if coef[0]+x@coef[1:]>0 else 1


def main():
    rows=bank()
    assert len(rows)==640
    refs=[Path(__file__),OUT/"inputs.json"]
    league.write_locked(OUT/"training-episodes.json",rows)
    refs.append(OUT/"training-episodes.json")
    league.write_locked(OUT/"fit-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    for seed in data.SEEDS:fit(seed,rows)
    for a in ARMS:
        picks=[route(r["seed"],a,r["x"]) for r in rows]
        print(a,"selected old",picks.count(0),"/",len(picks),flush=True)


if __name__=="__main__":
    data.init()
    main()

