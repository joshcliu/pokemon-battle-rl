"""Fit the proposal PPO transformer to matched natural terminal returns for legal alternatives."""
import functools
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import mb_ppo_alternative_moves as study

data,league,actor=study.data,study.league,study.ppo.actor
TARGET=study.ppo.TARGET
EPOCHS=6


def path(seed):return study.RUN/"models"/f"outside-ppo-{seed}.pt"


@functools.lru_cache(maxsize=4)
def trained(seed):
    ck=torch.load(path(seed),weights_only=True,map_location="cpu");assert seed==ck["seed"]
    model=actor.load(seed,TARGET,actor.UPDATES);model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False)


def bank(seed):
    returns={r["index"]:np.asarray(r["scores"],float) for r in data.read(study.OUT/"returns.json")["rows"]}
    rows=[]
    for r in data.read(study.OUT/"boards.json"):
        b=data.load_gzip(study.rootfile(r))["board"]
        f=b["frames"][seed]
        assert b["digest"]==r["digest"] and np.array_equal(f["pairs"],[r["actions"][j] for j in r["outside"]])
        y=returns[r["index"]]
        rows.append(dict(**r,frame=f,y=y,outcomes=y[:,r["outside"]]))
    return rows


def weights(rows,seed):
    rng=np.random.default_rng(729041+seed);w=rng.exponential(size=len(rows))
    for op,v in data.read(league.OUT/"weights.json")["weights"].items():
        ix=np.asarray([r["op"]==op for r in rows]);w[ix]*=v/w[ix].sum()
    return torch.tensor(w*len(w),dtype=torch.float32)


def fit(seed):
    rows=[r for r in bank(seed) if not r["validation"]]
    f=[r["frame"] for r in rows]
    q=torch.tensor(np.stack([r["outcomes"][:4].mean(0) for r in rows]),dtype=torch.float32)
    gen=torch.Generator().manual_seed(830144+seed);w=weights(rows,seed)
    model=actor.load(seed,TARGET,actor.UPDATES).eval()
    opt=torch.optim.AdamW([{"params":model.encoder.pokemon_encoder.layers[-1].parameters(),"lr":3.e-5},
                           {"params":model.head.parameters(),"lr":2.e-4}],eps=1.e-5,weight_decay=.001)
    def logits(ids):
        return model([f[int(i)] for i in ids])[0]/study.TEMP
    ids=torch.arange(len(rows))
    with torch.no_grad():
        old=torch.cat([logits(chunk).log_softmax(1) for chunk in ids.split(24)])
    prob=old.exp();adv=q-(prob*q).sum(1,keepdim=True)
    scale=adv.square().mean().sqrt().clamp_min(.03);adv/=scale
    curves=[]
    for epoch in range(EPOCHS):
        for ix in ids[torch.randperm(len(rows),generator=gen)].split(16):
            lp=logits(ix).log_softmax(1);ratio=(lp-old[ix]).exp()
            clipped=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            kl=(prob[ix]*(old[ix]-lp)).sum(1)
            loss=(w[ix]*(-(prob[ix]*clipped).sum(1)+.10*kl)).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            current=torch.cat([logits(i).log_softmax(1) for i in ids.split(24)])
            curves.append(dict(epoch=epoch+1,training_kl=float((w*(prob*(old-current)).sum(1)).mean()),
                         expected_gain=float((w*((current.exp()-prob)*q).sum(1)).mean()),
                         changed_top=int((current.argmax(1)!=old.argmax(1)).sum())))
    file=path(seed);file.parent.mkdir(exist_ok=True,parents=True);tmp=file.with_suffix(".tmp")
    torch.save(dict(seed=seed,model=model.state_dict()),tmp);tmp.replace(file)
    league.write_locked(study.OUT/f"fit-{seed}.json",dict(seed=seed,rows=len(rows),curves=curves,sha256=league.v1.filehash(file)))
    print(seed,curves[-1],flush=True)


def selected_gain(y,candidates,select,score):
    ids=[0,*candidates]
    j=ids[int(y[select][:,ids].mean(0).argmax())]
    return float((y[score,j]-y[score,0]).mean())


@torch.no_grad()
def summarize():
    splits=[(np.array(a),np.array(sorted(set(range(6))-set(a)))) for a in combinations(range(6),3)]
    # Evaluate each board with the model for its original actor seed.
    records=sorted([r for s in data.SEEDS for r in bank(s) if s==r["seed"]],key=lambda r:r["index"])
    cols=("original_tail_headroom","outside_headroom","outside_minus_tail","initial_proposal_gain","trained_proposal_gain",
          "trained_minus_initial","changed_top","changed_top_two","same_draw_outside_ceiling")
    result={}
    rng=np.random.default_rng(5435107)
    for held in (False,True):
        group=[r for r in records if r["validation"]==held];vs=[]
        for r in group:
            s=r["seed"];frame=[r["frame"]];y=r["y"]
            z0=actor.frozen(s,TARGET,actor.UPDATES)(frame)[0][0].numpy()
            z1=trained(s)(frame)[0][0].numpy()
            p0=np.argsort(-z0,kind="stable");p1=np.argsort(-z1,kind="stable")
            assert np.array_equal(p0,np.arange(4)), (s,r["index"],p0,z0)
            g0=np.mean([selected_gain(y,r["original"],a,b) for a,b in splits])
            g1=np.mean([selected_gain(y,r["outside"],a,b) for a,b in splits])
            # For fitting rows only these two draws were withheld from policy fitting.
            cut=slice(None) if held else slice(4,6)
            ref=y[cut,0].mean()
            a=y[cut,r["outside"][int(p0[0])]].mean()-ref;b=y[cut,r["outside"][int(p1[0])]].mean()-ref
            ceiling=max(0.,max(y[:,r["outside"]].mean(0))-y[:,0].mean())
            vs.append([g0,g1,g1-g0,a,b,b-a,float(p0[0]!=p1[0]),float(set(p0[:2])!=set(p1[:2])),ceiling])
        mean=np.zeros(len(cols));boot=np.zeros((24000,len(cols)))
        for op,w in data.read(league.OUT/"weights.json")["weights"].items():
            x=np.array([v for r,v in zip(group,vs,strict=True) if r["op"]==op]);mean+=w*x.mean(0)
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        result["held" if held else "fitting"]={k:dict(mean=float(mean[j]),interval=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,k in enumerate(cols)}
    league.write_locked(study.OUT/"branches.json",result)
    print(result["held"],flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=4);args=p.parse_args();data.init()
    refs=[Path(__file__),study.OUT/"boards.json",study.OUT/"returns.json",study.OUT/"inputs.json"]
    league.write_locked(study.OUT/"fitting.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    study.exp.pool(fit,list(data.SEEDS),min(4,args.jobs));summarize()

