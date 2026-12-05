"""Learn within-turn dependence in the opposing doubles order from real public trajectories."""
import argparse
from pathlib import Path

import numpy as np
import torch

import train_mb_contextual_replies as base

data=base.data
OUT=data.ROOT/"results/sketch5-mb-joint-response"
RUN=data.ROOT/"runs/sketch5-mb-joint-response"
FIELDS=("same_target","focused_damage","split_damage","fakeout_same","fakeout_other","protect_attack",
        "protect_spread","double_protect","redirect_setup","redirect_attack","both_switch",
        "protect_switch","spread_single","boost_attack","two_status","both_spread")


def terms(a,b,ta,tb):
    # a and b broadcast over choices; fields follow league_reply_features.cjs.
    hit_a,hit_b=a[...,4]+a[...,5],b[...,4]+b[...,5]
    same=((ta>=7)&(tb>=7)&((ta-7)%5>=3)&((ta-7)%5==(tb-7)%5)).float()
    split=a[...,7]*b[...,7]*(1-same)
    def either(l,r):
        return a[...,l]*b[...,r]+b[...,l]*a[...,r]
    return torch.stack(torch.broadcast_tensors(same,same*hit_a*hit_b,split*hit_a*hit_b,
        same*(a[...,17]*hit_b+b[...,17]*hit_a),split*(a[...,17]*hit_b+b[...,17]*hit_a),
        a[...,13]*hit_b+b[...,13]*hit_a,either(13,9),a[...,13]*b[...,13],either(14,19),
        a[...,14]*hit_b+b[...,14]*hit_a,a[...,1]*b[...,1],either(13,1),either(9,7),
        a[...,19]*hit_b+b[...,19]*hit_a,a[...,6]*b[...,6],a[...,9]*b[...,9]),dim=-1)


def checkpoint(seed):return OUT/f"pair-{seed}.json"


def logits(b,seed):
    p=data.read(base.checkpoint(seed))
    m=base.ReplyScorer(b["x"].shape[-1])
    for layer,name in ((m.hidden,"hidden"),(m.output,"output")):
        layer.load_state_dict({k:torch.tensor(v) for k,v in p[name].items()})
    out=[]
    with torch.no_grad():
        for i in torch.arange(len(b["x"])).split(64):
            x=b["x"][i].float()
            residual=m.output(m.hidden(x).tanh()).squeeze(-1).clamp(-8,8)
            out.append(p["temperature"]*b["prior"][i].float()+residual)
    return torch.cat(out)


def fit(b,score,seed):
    groups=[r for r in data.fixture_bank() if not r["validation"]]
    ix=base.training_indices(b,groups,np.random.default_rng(375982+seed))
    weights=base.importance(b,ix)[ix]
    ids=b["ids"][ix];y=b["y"][ix];z=score[ix]
    pa=base.masked_probs(z[:,:,0],ids[:,:,0]>=0)
    first=ids[:,:,0]==y[:,None,0,None]
    mass=(pa*first).sum(-1)
    x=b["x"][ix].float()
    a=(x[:,:,0]*first[...,None]).sum(2).unsqueeze(2)
    phi=terms(a,x[:,:,1],y[:,None,0,None],ids[:,:,1])
    ok=(ids[:,:,1]>=0)&base.compatible(y[:,None,0,None],ids[:,:,1])
    selected=ids[:,:,1]==y[:,None,1,None]
    parameter=torch.zeros(len(FIELDS),requires_grad=True)
    opt=torch.optim.LBFGS([parameter],max_iter=55,tolerance_grad=1.e-7,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        qb=base.masked_probs(z[:,:,1]+phi@parameter,ok)
        observed=(mass*(qb*selected).sum(-1)).mean(1)
        loss=(-observed.clamp_min(1.e-20).log()*weights).mean()+.03*parameter.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    assert torch.isfinite(parameter).all()
    return parameter.detach()


@torch.no_grad()
def validate(b,z,theta):
    samples=[[],[],[]]
    for ix in b["held"].nonzero().flatten().split(10):
        ids=b["ids"][ix];x=b["x"][ix].float();s=z[ix];y=b["y"][ix]
        left=ids[:,:,0,:,None];right=ids[:,:,1,None,:]
        ok=(right>=0)&base.compatible(left,right)
        pa=base.masked_probs(s[:,:,0],ids[:,:,0]>=0)
        pb=base.masked_probs(s[:,:,1,None,:]+terms(x[:,:,0,:,None,:],x[:,:,1,None,:,:],left,right)@theta,ok)
        marginal=(pa[...,None]*pb).sum(2)
        second=base.masked_probs(marginal.clamp_min(1e-30).log().unsqueeze(2),ok)
        plain=base.masked_probs(s[:,:,1,None,:].expand_as(pb),ok)
        for output,q in zip(samples,(plain,pb,second),strict=True):
            joint=pa[...,None]*q
            codes=(47*left.long().clamp_min(0)+right.long().clamp_min(0)).expand_as(joint)
            distribution=joint.new_zeros(len(ix),47*47)
            distribution.scatter_add_(1,codes.reshape(len(ix),-1),joint.reshape(len(ix),-1)/8)
            observed=(y[:,0]*47+y[:,1]).clamp(0,47*47-1)
            support=b["support"][ix]
            losses=-distribution[torch.arange(len(ix)),observed].clamp_min(1.e-20).log()
            top=(distribution.argmax(1)==observed)&support
            output.extend(zip(b["op"][ix].tolist(), support.tolist(), losses.tolist(), top.tolist(), strict=True))
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    metrics={}
    for name,rows in zip(("separate","conditional","marginal"),samples,strict=True):
        by={}
        for j,op in enumerate(data.league.OPPONENTS):
            group=[r for r in rows if r[0]==j]
            ok=[r for r in group if r[1]]
            by[op]=dict(n=len(group),supported=len(ok),nll=np.mean([r[2] for r in ok]).item(),top1=np.mean([r[3] for r in group]).item())
        metrics[name]=dict(by_opponent=by,weighted_nll=sum(w*by[op]["nll"] for op,w in weights.items()),
                           weighted_top1=sum(w*by[op]["top1"] for op,w in weights.items()))
    return metrics


def main(seed):
    data.init()
    ref=[Path(__file__), OUT/"protocol.md",data.OUT/"data.json",base.checkpoint(seed),data.OUT/f"prediction-{seed}.json"]
    data.league.write_locked(OUT/f"inputs-{seed}.json",{str(p.relative_to(data.ROOT)):data.league.v1.filehash(p) for p in ref})
    b=base.bank();s=logits(b,seed);theta=fit(b,s,seed)
    val=validate(b,s,theta)
    expected=data.read(data.OUT/f"prediction-{seed}.json")["comparison"]["learned"]
    assert np.isclose(expected["weighted_nll"],val["separate"]["weighted_nll"],atol=1e-5)
    assert np.isclose(expected["weighted_top1"],val["separate"]["weighted_top1"],atol=1e-6)
    data.league.v1.save(checkpoint(seed),dict(seed=seed,fields=FIELDS,theta=theta.tolist(),validation=val))
    print(seed,{k:(v["weighted_nll"],v["weighted_top1"]) for k,v in val.items()},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("seed",type=int,choices=data.SEEDS)
    main(ap.parse_args().seed)

