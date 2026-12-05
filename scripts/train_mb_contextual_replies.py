"""Fit an opponent policy on legal responses marginalized over the actor's public worlds."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

import mb_contextual_reply_learning as data

ARMS=("learnedreply","returngatedreply")
TOKENS=47
EPOCHS=18


def checkpoint(seed):
    return data.OUT/f"response-{seed}.json"


class ReplyScorer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.hidden=nn.Linear(width,48)
        self.output=nn.Linear(48,1)
        self.raw_temp=nn.Parameter(torch.tensor(math.log(.8)))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @property
    def temperature(self):
        return .2+1.8*self.raw_temp.sigmoid()

    def forward(self,x,prior):
        delta=self.output(self.hidden(x.float()).tanh()).squeeze(-1).clamp(-8,8)
        return self.temperature*prior.float()+delta,delta


def compatible(a,b):
    return ~(((a>=27)&(b>=27)) | ((a>=1)&(a<=6)&(a==b)))


def masked_probs(logits,mask):
    z=logits.masked_fill(~mask,-1.e6)
    exp=(z-z.amax(-1,keepdim=True)).exp()*mask
    return exp/exp.sum(-1,keepdim=True).clamp_min(1.e-20)


def target_prob(scores,ids,y):
    a,b=y.unbind(1)
    p=masked_probs(scores[:,:,0],ids[:,:,0]>=0)
    second=(ids[:,:,1]>=0)&compatible(a[:,None,None],ids[:,:,1])
    q=masked_probs(scores[:,:,1],second)
    pa=(p*(ids[:,:,0]==a[:,None,None])).sum(-1)
    pb=(q*(ids[:,:,1]==b[:,None,None])).sum(-1)
    return (pa*pb).mean(1)


def dense_probs(scores,ids):
    n,w=scores.shape[:2]
    dense=scores.new_zeros(n,w,2,TOKENS)
    legal=ids>=0
    for slot in (0,1):
        mass=masked_probs(scores[:,:,slot],legal[:,:,slot])
        dense[:,:,slot].scatter_add_(2,ids[:,:,slot].clamp_min(0).long(),mass)
    tokens=torch.arange(TOKENS,device=scores.device)
    compat=compatible(tokens[:,None],tokens[None,:])
    p=dense[:,:,0,:,None];q=dense[:,:,1,None,:]*compat
    q=q/q.sum(-1,keepdim=True).clamp_min(1.e-20)
    return (p*q).mean(1)


def bank():
    summary=data.read(data.OUT/"data.json")
    rows=[];max_options=0
    for game in summary["fixtures"]:
        path=data.filename(game,game["rep"])
        assert data.league.v1.filehash(path)==game["sha256"]
        record=data.load_gzip(path)
        for r in record["rows"]:
            rows.append((r,game))
            max_options=max(max_options,r["ids"].shape[-1])
    n=len(rows);width=rows[0][0]["features"].shape[-1]
    ids=torch.full((n,8,2,max_options),-1,dtype=torch.int8)
    old=torch.zeros_like(ids,dtype=torch.float16)
    x=torch.zeros((*ids.shape,width),dtype=torch.float16)
    y=[];op=[];fixture=[];held=[]
    for t,(r,g) in enumerate(rows):
        k=r["ids"].shape[-1]
        ids[t,:,:,:k]=torch.from_numpy(r["ids"]);old[t,:,:,:k]=torch.from_numpy(r["prior"])
        x[t,:,:,:k]=torch.from_numpy(r["features"])
        y.append(r["target"]);op.append(data.league.OPPONENTS.index(g["op"]));fixture.append(g["index"]);held.append(g["validation"])
    y=torch.tensor(y)
    # Apply the same legality and two-command conflicts as the simulated response sampler.
    first=(ids[:,:,0]==y[:,0,None,None]).any(-1)
    second=(ids[:,:,1]==y[:,1,None,None]).any(-1)
    support=(first&second).any(1)&(y>=0).all(1)&compatible(y[:,0],y[:,1])
    return dict(x=x,prior=old,ids=ids,y=y,op=torch.tensor(op),fixture=torch.tensor(fixture),held=torch.tensor(held),support=support)


def importance(b,ix):
    ws=data.read(data.league.OUT/"weights.json")["weights"]
    target=torch.tensor([ws[o] for o in data.league.OPPONENTS])
    counts=torch.bincount(b["op"][ix],minlength=len(target)).clamp_min(1)
    return (target*len(ix)/counts)[b["op"]]


@torch.no_grad()
def assess(m,b,all_ids):
    rows=[]
    for ix in all_ids.split(32):
        scores,_=m(b["x"][ix],b["prior"][ix])
        dist=dense_probs(scores,b["ids"][ix])
        target=b["y"][ix].clamp_min(0)
        true=target_prob(scores,b["ids"][ix],b["y"][ix])
        supported=b["support"][ix]
        check=dist[torch.arange(len(ix)),target[:,0],target[:,1]]
        torch.testing.assert_close(check[supported],true[supported],atol=2e-6,rtol=2e-5)
        top=dist.flatten(1).argmax(1)
        for j,t in enumerate(ix.tolist()):
            rows.append((int(b["op"][t]),bool(supported[j]),float(-true[j].clamp_min(1e-20).log()),
                        int(top[j])==int(47*target[j,0]+target[j,1]) and bool(supported[j])))
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    result={}
    for j,op in enumerate(data.league.OPPONENTS):
        group=[r for r in rows if r[0]==j];ok=[r for r in group if r[1]]
        assert ok
        result[op]=dict(n=len(group),supported=len(ok),supported_nll=float(np.mean([r[2] for r in ok])),
                        all_top1=float(np.mean([r[3] for r in group])),coverage=len(ok)/len(group))
    return dict(by_opponent=result,weighted_nll=sum(w*result[k]["supported_nll"] for k,w in weights.items()),
                weighted_top1=sum(w*result[k]["all_top1"] for k,w in weights.items()),n=len(rows),supported=sum(r[1] for r in rows))


def fit_epochs(b,ix,seed,epochs,dev=None):
    torch.manual_seed(172895+seed)
    model=ReplyScorer(b["x"].shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
    w=importance(b,ix)
    curves=[];checkpoints=[];generator=torch.Generator().manual_seed(918421+seed)
    for epoch in range(1,epochs+1):
        losses=[]
        for ids in ix[torch.randperm(len(ix),generator=generator)].split(48):
            score,delta=model(b["x"][ids],b["prior"][ids])
            prob=target_prob(score,b["ids"][ids],b["y"][ids])
            reg=(delta.square()*(b["ids"][ids]>=0)).sum((1,2,3))/(b["ids"][ids]>=0).sum((1,2,3)).clamp_min(1)
            loss=((-prob.clamp_min(1e-20).log()+.0015*reg)*w[ids]).mean()
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            losses.append(loss.item())
        curves.append(float(np.mean(losses)))
        if dev is not None:checkpoints.append(assess(model,b,dev)["weighted_nll"])
    return model,curves,checkpoints


def training_indices(b,groups,rng):
    ids=[]
    for op in data.league.OPPONENTS:
        usable=[r for r in groups if r["op"]==op]
        sample=rng.choice([r["index"] for r in usable],len(usable),replace=True)
        for g in sample:ids.append(((b["fixture"]==int(g))&b["support"]).nonzero().flatten())
    return torch.cat(ids)


def fit(seed):
    b=bank();groups=data.fixture_bank()
    rng=np.random.default_rng(671230+seed)
    inner=[];outer=[]
    for op in data.league.OPPONENTS:
        subset=[r for r in groups if not r["validation"] and r["op"]==op]
        perm=rng.permutation(len(subset));cut=max(2,int(len(perm)/6))
        inner.extend(subset[j] for j in perm[:cut]);outer.extend(subset[j] for j in perm[cut:])
    internal=torch.isin(b["fixture"],torch.tensor([r["index"] for r in inner])).nonzero().flatten()
    ixs=training_indices(b,outer,rng)
    _,_,history=fit_epochs(b,ixs,seed,EPOCHS,internal)
    epoch=1+int(np.argmin(history))
    fitting=training_indices(b,[r for r in groups if not r["validation"]],rng)
    model,curves,_=fit_epochs(b,fitting,seed,epoch)
    valid=b["held"].nonzero().flatten()
    original=ReplyScorer(b["x"].shape[-1])
    comparison=dict(original=assess(original,b,valid),learned=assess(model,b,valid))
    def layer(net):return dict(weight=net.weight.detach().tolist(),bias=net.bias.detach().tolist())
    params=dict(id=f"league-response-{seed}",temperature=float(model.temperature.detach()),hidden=layer(model.hidden),output=layer(model.output))
    data.league.v1.save(checkpoint(seed),params)
    data.league.v1.save(data.OUT/f"prediction-{seed}.json",dict(seed=seed,epochs=epoch,curves=curves,inner_nll=history,
          fitting_rows=int((~b["held"]).sum()),supported_fitting_rows=int((~b["held"]&b["support"]).sum()),
          internal_fixtures=[r["index"] for r in inner],comparison=comparison))
    print(seed,epoch,comparison["original"]["weighted_nll"],comparison["learned"]["weighted_nll"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("seed",type=int,choices=data.SEEDS)
    args=ap.parse_args();data.init()
    data.league.write_locked(data.OUT/"supervised-inputs.json",{str(p.relative_to(data.ROOT)):data.league.v1.filehash(p)
        for p in (Path(__file__),data.OUT/"data.json",data.OUT/"collection-inputs-v2.json",data.OUT/"protocol.md")})
    fit(args.seed)

