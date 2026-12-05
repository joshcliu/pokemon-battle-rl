"""PPO over the probability of the physical move ultimately executed by search."""
import argparse
from pathlib import Path

import numpy as np
import torch

import mb_onpolicy_search_credit as study

data,league,OUT=study.data,study.league,study.OUT


def physical_log_mass(log_prob,matches):
    return log_prob.masked_fill(~matches,-torch.inf).logsumexp(-1)


def clipped(ratio,adv):
    return torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)


def arrays(arm,u,seed):
    rows=[r for r in data.read(OUT/"inputs.json")["training"][u] if r["seed"]==seed]
    episodes=[data.load_gzip(study.episode_path(arm,u,r["index"])) for r in rows]
    weighted=data.read(league.OUT/"weights.json")["weights"]
    scores=np.array([(1+ep["reward"])/2 for ep in episodes])
    advantage=np.empty(len(rows));weight=np.empty(len(rows))
    for op,w in weighted.items():
        ix=np.flatnonzero([r["op"]==op for r in rows]);v=scores[ix]
        advantage[ix]=v-(v.sum()-v)/(len(v)-1)
        weight[ix]=w*len(rows)/len(v)
    scale=max(.20,np.sqrt(np.average(advantage**2,weights=weight)))
    samples=[];counter=[];turns=0
    for r,ep,a,w in zip(rows,episodes,advantage,weight,strict=True):
        turns+=len(ep["frames"])
        for f in ep["frames"]:
            if f["classes"]>1:samples.append((f,a/scale,w))
        if arm==study.BRANCH and ep["board"]:
            b=ep["board"];rec=data.read(study.ends_path(u,r["index"]))
            assert (rec["digest"],rec["frame"])==(b["digest"],b["frame"])
            actions=np.array(b["actions"]);eq=(actions[:,None]==actions[None,:]).all(-1)
            y=np.array(rec["scores"],np.float32)
            assert y.shape==(3,3)
            f=ep["frames"][b["frame"]]
            assert np.all(eq[f["chosen"]]==f["matches"])
            for j in range(3):
                assert np.array_equal(y[:,j:j+1]*np.ones((1,int(eq[j].sum()))),y[:,eq[j]])
            target=y.mean(0)
            counter.append((f,eq,(target-np.exp(f["logp"])@target)/scale,w))
    return samples,counter,dict(rollout_games=len(rows),offers=turns,variable_visits=len(samples),terminal_mean=float(scores.mean()),matched_boards=len(counter))


def fit(job):
    arm,u,seed=job
    dest=study.parameter_path(arm,seed,u+1)
    samples,counter,counts=arrays(arm,u,seed)
    def tensor(x):return torch.as_tensor(np.stack(x),dtype=torch.float32)
    def features(records):return tensor([r[0]["x"] for r in records]),tensor([r[0]["logp"] for r in records])
    x,lp0=features(samples)
    mask=torch.from_numpy(np.stack([r[0]["matches"] for r in samples]))
    a,weight=tensor([r[1] for r in samples]),tensor([r[2] for r in samples])
    old=study.weights(arm,seed,u)
    beta=torch.nn.Parameter(torch.zeros(x.shape[-1]) if old is None else torch.from_numpy(old.copy()))
    start=torch.from_numpy(study.LOG_PRIOR)
    def logits(batch):return (start+batch@beta).log_softmax(-1)
    with torch.no_grad():torch.testing.assert_close(logits(x),lp0,atol=3e-5,rtol=1e-5)
    previous=physical_log_mass(lp0,mask)
    if counter:
        bx,b0=features(counter)
        eq=torch.from_numpy(np.stack([r[1] for r in counter]))
        ba,bw=tensor([r[2] for r in counter]),tensor([r[3] for r in counter])
        old_branch=physical_log_mass(b0[:,None,:],eq)
        torch.testing.assert_close(logits(bx).detach(),b0,atol=3e-5,rtol=1e-5)
    rng=torch.Generator().manual_seed(178221+seed+31*u)
    brng=torch.Generator().manual_seed(610127+seed+31*u)
    opt=torch.optim.AdamW([beta],lr=.008,weight_decay=.03)
    curve=[]
    for epoch in range(8):
        before=beta.detach().clone()
        for ix in torch.randperm(len(x),generator=rng).split(48):
            lp=logits(x[ix])
            ratio=(physical_log_mass(lp,mask[ix])-previous[ix]).exp()
            kl=(lp.exp()*(lp-lp0[ix])).sum(1)
            anchor=(lp.exp()*(lp-start)).sum(1)
            loss=(weight[ix]*(-clipped(ratio,a[ix])+.12*kl+.04*anchor)).mean()
            if counter:
                j=torch.randint(len(counter),(min(48,len(counter)),),generator=brng)
                new=logits(bx[j])
                ratio_b=(physical_log_mass(new[:,None,:],eq[j])-old_branch[j]).exp()
                loss=loss-(bw[j]*(b0[j].exp()*clipped(ratio_b,ba[j])).sum(1)).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([beta],1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            lp=logits(x);kl=float((lp0.exp()*(lp0-lp)).sum(-1).mean())
            if kl>.055:
                beta.copy_(before);curve.append(dict(epoch=epoch+1,rejected_kl=kl));break
            curve.append(dict(epoch=epoch+1,kl=kl,changed=int((lp.argmax(-1)!=0).sum())))
    with torch.no_grad():
        out=logits(x)
        stats=dict(kl=float((lp0.exp()*(lp0-out)).sum(-1).mean()),changed=int((out.argmax(-1)!=0).sum()))
    league.write_locked(dest,dict(arm=arm,seed=seed,update=u+1,weights=beta.detach().numpy().tolist(),curve=curve,**stats,**counts))
    print(arm,seed,u+1,stats,counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arm",required=True,choices=(study.PG,study.BRANCH));p.add_argument("--update",type=int,choices=(0,1),required=True)
    args=p.parse_args();data.init()
    refs=[Path(__file__),OUT/"inputs.json",OUT/f"trajectories-{study.rollout_arm(args.arm,args.update)}-{args.update}.json"]
    if args.arm==study.BRANCH:refs.append(OUT/f"counterfactuals-{args.update}.json")
    if args.update:refs.extend(study.parameter_path(args.arm,k,args.update) for k in data.SEEDS)
    league.write_locked(OUT/f"optimizer-{args.arm}-{args.update}.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    study.s.old.exp.pool(fit,[(args.arm,args.update,k) for k in data.SEEDS],4)

