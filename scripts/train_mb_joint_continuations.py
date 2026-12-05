"""Learn later simulated opposing pair scores using only features available inside Showdown."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_mb_joint_response as study

base=study.base
data=base.data
OUT=data.ROOT/"results/sketch5-mb-joint-continuations"
RUN=data.ROOT/"runs/sketch5-mb-joint-continuations"


class Scorer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.h=nn.Linear(width,12);self.out=nn.Linear(12,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,x):
        x=x.float()
        residual=self.out(self.h(x).tanh()).squeeze(-1).clamp(-6,6)
        return 5*x[...,0]+residual,residual


def joint(scores,ids):
    left=ids[:,:,0,:,None];right=ids[:,:,1,None,:]
    mask=(left>=0)&(right>=0)&base.compatible(left,right)
    energy=scores[:,:,0,:,None]+scores[:,:,1,None,:]
    p=base.masked_probs(energy.flatten(2),mask.flatten(2)).reshape_as(energy)
    return p


def target(p,ids,y):
    first=ids[:,:,0,:,None]==y[:,None,0,None,None]
    second=ids[:,:,1,None,:]==y[:,None,1,None,None]
    return (p*first*second).sum((2,3)).mean(1)


@torch.no_grad()
def evaluate(model,b,indices,full):
    rows=[]
    for ix in indices.split(32):
        ids=b["ids"][ix];y=b["y"][ix];scores,_=model(b["x"][ix])
        p=joint(scores,ids);pr=target(p,ids,y);ok=b["support"][ix]
        top=torch.zeros_like(ok)
        if full:
            codes=(47*ids[:,:,0,:,None].long().clamp_min(0)+ids[:,:,1,None,:].long().clamp_min(0))
            dense=p.new_zeros(len(ix),47*47)
            dense.scatter_add_(1,codes.reshape(len(ix),-1),p.reshape(len(ix),-1)/8)
            idx=(47*y[:,0]+y[:,1]).clamp(0,47*47-1)
            torch.testing.assert_close(dense[torch.arange(len(ix)),idx][ok],pr[ok],atol=1e-6,rtol=2e-5)
            top=(dense.argmax(1)==idx)&ok
        rows.extend(zip(b["op"][ix].tolist(),ok.tolist(),(-pr.clamp_min(1.e-20).log()).tolist(),top.tolist(),strict=True))
    weights=data.read(data.league.OUT/"weights.json")["weights"];by={}
    for j,op in enumerate(data.league.OPPONENTS):
        a=[r for r in rows if r[0]==j];valid=[r for r in a if r[1]]
        by[op]=dict(n=len(a),supported=len(valid),nll=float(np.mean([r[2] for r in valid])),top1=float(np.mean([r[3] for r in a])))
    return dict(by_opponent=by,weighted_nll=sum(w*by[op]["nll"] for op,w in weights.items()),
                weighted_top1=sum(w*by[op]["top1"] for op,w in weights.items()))


def optimize(b,ix,seed,n,hold=None):
    torch.manual_seed(619250+seed)
    m=Scorer(b["x"].shape[-1]);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
    weights=base.importance(b,ix);g=torch.Generator().manual_seed(905300+seed);history=[]
    for _ in range(n):
        for rows in ix[torch.randperm(len(ix),generator=g)].split(48):
            ids=b["ids"][rows];score,delta=m(b["x"][rows])
            p=target(joint(score,ids),ids,b["y"][rows])
            mask=ids>=0;norm=(delta.square()*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
            loss=((-p.clamp_min(1.e-20).log()+.003*norm)*weights[rows]).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        if hold is not None:history.append(evaluate(m,b,hold,False)["weighted_nll"])
    return m,history


def main(s):
    data.init();torch.set_num_threads(2)
    refs=(Path(__file__),OUT/"protocol.md",data.OUT/"collection-inputs-v2.json",data.OUT/"data.json")
    data.league.write_locked(OUT/f"inputs-{s}.json",{str(p.relative_to(data.ROOT)):data.league.v1.filehash(p) for p in refs})
    b=base.bank();groups=[r for r in data.fixture_bank() if not r["validation"]]
    inner=set(data.read(data.OUT/f"prediction-{s}.json")["internal_fixtures"])
    rng=np.random.default_rng(893107+s)
    quick=base.training_indices(b,[r for r in groups if r["index"] not in inner],rng)
    hold=torch.isin(b["fixture"],torch.tensor(sorted(inner))).nonzero().flatten()
    _,curve=optimize(b,quick,s,18,hold)
    epoch=1+int(np.argmin(curve));full=base.training_indices(b,groups,rng)
    model,_=optimize(b,full,s,epoch)
    held=b["held"].nonzero().flatten()
    initial=evaluate(Scorer(b["x"].shape[-1]),b,held,True);fitted=evaluate(model,b,held,True)
    def layer(q):return dict(weight=q.weight.detach().tolist(),bias=q.bias.detach().tolist())
    data.league.v1.save(OUT/f"model-{s}.json",dict(seed=s,hidden=layer(model.h),out=layer(model.out)))
    data.league.v1.save(OUT/f"prediction-{s}.json",dict(seed=s,epochs=epoch,curve=curve,original=initial,learned=fitted))
    print(s,epoch,initial["weighted_nll"],fitted["weighted_nll"],flush=True)


def decision():
    rows=[data.read(OUT/f"prediction-{s}.json") for s in data.SEEDS]
    summary={a:{k:float(np.mean([r[a][k] for r in rows])) for k in ("weighted_nll","weighted_top1")} for a in ("original","learned")}
    gain=summary["original"]["weighted_nll"]-summary["learned"]["weighted_nll"]
    data.league.v1.save(OUT/"prediction.json",dict(results=summary,log_loss_gain=gain,proceed=bool(gain>=.05)))
    print(summary,gain,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,choices=data.SEEDS);s=ap.parse_args().seed
    if s is None:decision()
    else:main(s)

