"""Train PPO over two-element shortlists using independent-draw coverage credit."""
import argparse
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
from torch import nn

import mb_champion_proposal_coverage as study

s,data,league,OUT,RUN=study.s,study.data,study.league,study.OUT,study.RUN
SUBSETS=list(combinations(range(6),2))
INDEX=torch.tensor(SUBSETS)


def rewards(y):
    # Evaluate the chosen command on draws disjoint from those used to select it.
    n=len(y);assert y.shape==(n,7) and n in (4,6)
    ids=np.column_stack((np.zeros(len(SUBSETS),dtype=int),np.array(SUBSETS)+1))
    means=y[:,1:].mean(0)[np.array(SUBSETS)].mean(1)-y[:,0].mean()
    coverage=np.zeros(len(SUBSETS));splits=list(combinations(range(n),n//2))
    for k in splits:
        other=sorted(set(range(n))-set(k))
        chosen=ids[np.arange(len(ids)),y[list(k)].mean(0)[ids].argmax(1)]
        coverage+=((y[other][:,chosen]-y[other,:1]).mean(0))/len(splits)
    return means,coverage


def features(frame,prior):
    pairs=frame["pairs"]
    x=frame["phi"].clip(-3,3)
    ab=np.array(SUBSETS);a,b=ab.T
    z=np.clip((prior-prior.max())/3.,-3,0)
    return np.column_stack([np.abs(x[a]-x[b]),.5*(x[a]+x[b]),(pairs[a]!=pairs[b]).sum(1)/2,
                            np.maximum(z[a],z[b]),np.minimum(z[a],z[b])]).astype(np.float32)


def example(frame,prior,reference):
    z=np.clip((prior-prior.max())/3.,-3,0)
    start=z[np.array(SUBSETS)].sum(1)*.18
    start[0]+=.36
    return dict(frame=frame,original=reference,features=features(frame,prior),start=start.astype(np.float32))


class PairPolicy(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.core=s.actor.load(seed,s.original.fit.TARGET,s.actor.UPDATES)
        self.pair=nn.Linear(2*len(s.ei.fitted(seed))+3,1,bias=False)
        nn.init.zeros_(self.pair.weight)
        self.register_buffer("center",torch.zeros(self.pair.in_features))
        self.register_buffer("scale",torch.ones(self.pair.in_features))

    def forward(self,batch):
        frames=[r["frame"] for r in batch]
        delta=self.core(frames)[0]-torch.from_numpy(np.stack([r["original"] for r in batch]))
        pub=torch.from_numpy(np.stack([r["features"] for r in batch]))
        init=torch.from_numpy(np.stack([r["start"] for r in batch]))
        return init+delta[:,INDEX].mean(2)+self.pair(((pub-self.center)/self.scale).clamp(-5,5)).squeeze(-1)


def path(arm,seed):return RUN/"models"/f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def frozen(arm,seed):
    ck=torch.load(path(arm,seed),weights_only=True,map_location="cpu")
    assert (arm,seed)==(ck["arm"],ck["seed"])
    m=PairPolicy(seed);m.load_state_dict(ck["state"])
    return m.eval().requires_grad_(False)


def dataset(seed):
    roots=[r for r in data.read(OUT/"boards.json") if r["board"]]
    returns={(t["index"],t["draw"]):t for t in data.read(OUT/"returns.json")["rows"]}
    out=[]
    ref=s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)
    with torch.no_grad():
        for r in roots:
            b=data.load_gzip(study.rootfile(r["index"]))["board"]
            y=np.stack([returns[r["index"],d]["scores"] for d in range(6 if r["validation"] else 4)])
            ex=example(b["frame"],b["prior"],ref([b["frame"]])[0][0].numpy().copy())
            mean,coverage=rewards(y)
            out.append(dict(index=r["index"],seed=r["seed"],op=r["op"],held=r["validation"],example=ex,mean=mean,coverage=coverage))
    return out


def fit(seed):
    rows=[r for r in dataset(seed) if not r["held"]]
    examples=[r["example"] for r in rows]
    rng=np.random.default_rng(502155+seed)
    w=rng.exponential(size=len(rows))
    for op in study.CHAMPIONS:
        mask=np.array([r["op"]==op for r in rows])
        w[mask]*=.5/w[mask].sum()
    weights=torch.tensor(w*len(rows),dtype=torch.float32)
    x=np.stack([e["features"] for e in examples])
    center=np.einsum("b,bjd->d",w,x)/len(SUBSETS)
    scale=np.sqrt(np.einsum("b,bjd->d",w,(x-center)**2)/len(SUBSETS)).clip(.075,None)
    ids=torch.arange(len(rows))
    reference=torch.from_numpy(np.stack([e["start"] for e in examples])).log_softmax(1)
    pi=reference.exp()
    for arm,key in ((study.MEAN,"mean"),(study.COVER,"coverage")):
        net=PairPolicy(seed).eval()
        net.center.copy_(torch.from_numpy(center));net.scale.copy_(torch.from_numpy(scale))
        y=torch.tensor(np.stack([r[key] for r in rows]),dtype=torch.float32)
        adv=y-(pi*y).sum(1,keepdim=True)
        adv/=((weights[:,None]*pi*adv.square()).sum(1).mean().sqrt().clamp_min(.025))
        opt=torch.optim.AdamW([{"params":net.core.encoder.pokemon_encoder.layers[-1].parameters(),"lr":2e-5},
            {"params":net.core.head.parameters(),"lr":1e-4},{"params":net.pair.parameters(),"lr":.015}],eps=1e-5,weight_decay=.01)
        gen=torch.Generator().manual_seed(498323+seed)
        def logits(ix):return net([examples[int(i)] for i in ix]).log_softmax(1)
        def all_logits():return torch.cat([logits(ix) for ix in ids.split(24)])
        with torch.no_grad():torch.testing.assert_close(all_logits(),reference,atol=7e-5,rtol=1e-5)
        curve=[]
        for epoch in range(8):
            for ix in ids[torch.randperm(len(rows),generator=gen)].split(24):
                lp=logits(ix);ratio=(lp-reference[ix]).exp()
                improvement=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                kl=(pi[ix]*(reference[ix]-lp)).sum(1)
                loss=(weights[ix]*(-(pi[ix]*improvement).sum(1)+.10*kl)).mean()
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                lp=all_logits()
                curve.append(dict(epoch=epoch+1,changed=int((lp.argmax(1)!=0).sum()),kl=float((weights*(pi*(reference-lp)).sum(1)).mean())))
        dest=path(arm,seed);dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(".tmp")
        torch.save(dict(seed=seed,arm=arm,state=net.state_dict()),tmp);tmp.replace(dest)
        league.write_locked(OUT/"models"/f"{arm}-{seed}.json",dict(arm=arm,seed=seed,fitting_boards=len(rows),curve=curve,sha256=league.v1.filehash(dest)))
        print(seed,arm,curve[-1],flush=True)


@torch.no_grad()
def validation():
    records=[]
    for seed in data.SEEDS:
        for row in dataset(seed):
            if not row["held"] or row["seed"]!=seed:continue
            ps=[0,SUBSETS.index((0,2)),*[int(frozen(a,seed)([row["example"]]).argmax()) for a in study.ARMS[2:]]]
            records.append(dict(index=row["index"],op=row["op"],picks=ps,coverage=row["coverage"][ps].tolist(),mean=row["mean"][ps].tolist()))
    rng=np.random.default_rng(802315)
    point=np.zeros(4);boot=np.zeros((16000,4))
    for op in study.CHAMPIONS:
        x=np.array([r["coverage"] for r in records if r["op"]==op])
        point+=.5*x.mean(0);boot+=.5*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    league.write_locked(OUT/"branch-eval.json",dict(coverage=point.tolist(),ci=np.quantile(boot,[.025,.975],axis=0).T.tolist(),
        delta=(point-point[0]).tolist(),paired_ci=np.quantile(boot-boot[:,:1],[.025,.975],axis=0).T.tolist(),rows=records))
    print("held boards",len(records),"repeatable proposal gains",point,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","validation"));p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args();data.init()
    if a.stage=="fit":s.old.exp.pool(fit,list(data.SEEDS),a.jobs)
    else:validation()

