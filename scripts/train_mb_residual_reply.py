"""Supervise a public transformer's residual against the actual legal world distributions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

import mb_residual_reply_data as study

net,exp,data,league=study.net,study.exp,study.data,study.league
C=exp.CLASSES


class Residual(nn.Module):
    def __init__(self,s):
        super().__init__()
        self.encoder=net.load(s,exp.ARMS[1],0).requires_grad_(False)
        self.encoder.attention.requires_grad_(True)
        self.encoder.enemy_choice.requires_grad_(True)
        self.unary=nn.Linear(32,1)
        self.l=nn.Linear(32,8);self.r=nn.Linear(32,8)
        nn.init.zeros_(self.unary.weight);nn.init.zeros_(self.unary.bias)
        nn.init.zeros_(self.r.weight);nn.init.zeros_(self.r.bias)

    def forward(self,b):
        choices=[]
        with self.encoder.enemy_choice.register_forward_hook(lambda _m,_x,out:choices.append(out)):
            joint,_=self.encoder.forecast(b,self.encoder.encode(b))
        a,c=choices
        value=self.unary(a)+self.unary(c).transpose(1,2)+self.l(a)@self.r(c).transpose(1,2)/8**.5
        return 1.5*(value/1.5).tanh(),joint


def dense(worlds):
    out=np.zeros((len(worlds),C*C+1),np.float32)
    for i,w in enumerate(worlds):
        for k,p in w:out[i,int(k)]=p
    assert np.allclose(out.sum(1),1.,atol=1e-6) and 0<len(out)<=8
    return out


def dataset(s):
    frames=defaultdict(list)
    for r in data.load_gzip(net.cache_file(s)):frames[r["index"]].append(r)
    rows=[]
    for r in data.read(study.OUT/"worlds.json"):
        g=data.load_gzip(study.collect_file(r))
        for x in g["rows"]:
            f=frames[r["index"]][x["row"]]
            assert f["validation"]==r["validation"]
            rows.append(dict(**f,world=dense(x["worlds"])))
    return rows


def predict(model,rs):
    b=net.batch(rs,False)
    shift,joint=model(b)
    worlds=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(r["world"]) for r in rs],batch_first=True)
    counts=(worlds.sum(-1)>0).sum(1).clamp_min(1)
    extended=torch.nn.functional.pad(shift.flatten(1),(0,1))
    corrected=worlds*extended.exp()[:,None,:]
    corrected=corrected/corrected.sum(-1,keepdim=True).clamp_min(1e-24)
    p0=worlds.sum(1)/counts[:,None];p=corrected.sum(1)/counts[:,None]
    probs=[z[:,:-1].reshape(-1,C,C) for z in (p0,p)]
    probs.append(joint.exp())
    return probs, (p0*extended.square()).sum(1)


def observed(p,y):
    a,b=y.unbind(1);ix=torch.arange(len(a))
    return torch.where((a>=0)&(b>=0),p[ix,a.clamp_min(0),b.clamp_min(0)],torch.where(a>=0,
                       p.sum(2)[ix,a.clamp_min(0)],p.sum(1)[ix,b.clamp_min(0)]))


def checkpoint(s):return study.RUN/"models"/f"residual-{s}.pt"


def analyze(rows):
    weights=data.read(league.OUT/"weights.json")["weights"];per={}
    for o,w in weights.items():
        cells=[r for r in rows if r["op"]==o]
        kept=[r for r in cells if r["supported"]]
        both=[r for r in cells if min(r["y"])>=0]
        assert kept and both
        per[o]=dict(n=len(cells),supported=len(kept),joint=len(both),
                loss=np.mean([r["loss"] for r in kept],0).tolist(),
                exact=np.mean([[float(i==C*r["y"][0]+r["y"][1]) for i in r["picks"]] for r in both],0).tolist())
    return dict(by_op=per,loss=sum(w*np.array(per[o]["loss"]) for o,w in weights.items()).tolist(),
                exact=sum(w*np.array(per[o]["exact"]) for o,w in weights.items()).tolist())


def train(s):
    dest=checkpoint(s)
    if dest.exists():return
    torch.manual_seed(885712+s)
    model=Residual(s).eval();rows=dataset(s)
    fit=[r for r in rows if not r["validation"]];held=[r for r in rows if r["validation"]]
    weights=data.read(league.OUT/"weights.json")["weights"]
    ops=[r["op"] for r in fit];importance=torch.tensor([weights[o]*len(fit)/ops.count(o) for o in ops])
    opt=torch.optim.AdamW([dict(params=[p for p in model.encoder.parameters() if p.requires_grad],lr=.00012),
         dict(params=[p for n,p in model.named_parameters() if not n.startswith("encoder.")],lr=.0015)],weight_decay=.005)
    rng=torch.Generator().manual_seed(801491+s);losses=[]
    for epoch in range(10):
        ep=[]
        for ix in torch.randperm(len(fit),generator=rng).split(32):
            sample=[fit[i] for i in ix.tolist()]
            probs,reg=predict(model,sample);y=torch.as_tensor(np.stack([r["y"] for r in sample]))
            base,actual=[observed(p,y) for p in probs[:2]]
            if epoch==0 and not ep:torch.testing.assert_close(base,actual,rtol=1e-5,atol=1e-7)
            mask=base>1e-9
            if not mask.any():continue
            w=importance[ix][mask]
            loss=(w*(-actual[mask].clamp_min(1e-14).log()+.04*reg[mask])).sum()/w.sum()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.75,error_if_nonfinite=True);opt.step()
            ep.append(float(loss.detach()))
        losses.append(float(np.mean(ep)))
    details=[]
    reference=net.frozen(s,exp.ARMS[1],0)
    with torch.no_grad():
        for i in range(0,len(held),32):
            block=held[i:i+32]
            y=torch.as_tensor(np.stack([r["y"] for r in block]))
            ps,_=predict(model,block)
            b=net.batch(block,False)
            direct,_=reference.forecast(b,reference.encode(b))
            ps[-1]=direct.exp()
            pp=torch.stack([observed(p,y) for p in ps],1)
            picks=torch.stack([p.flatten(1).argmax(1) for p in ps],1)
            for j,r in enumerate(block):
                details.append(dict(index=r["index"],op=r["op"],y=y[j].tolist(),supported=bool(pp[j,0]>1e-9),
                                    loss=(-pp[j].clamp_min(1e-14).log()).tolist(),picks=picks[j].tolist()))
    metrics=analyze(details)
    league.write_locked(study.OUT/f"fit-{s}.json",dict(seed=s,train=len(fit),held=len(held),train_losses=losses,
                  metric_order=["incumbent","residual","direct_neural"],metrics=metrics,positions=details))
    net.save_model(dest,model,seed=s,update=0);print(s,metrics["loss"],metrics["exact"],flush=True)


def decision():
    fits=[data.read(study.OUT/f"fit-{s}.json") for s in data.SEEDS]
    loss=np.mean([r["metrics"]["loss"] for r in fits],0);exact=np.mean([r["metrics"]["exact"] for r in fits],0)
    league.write_locked(study.OUT/"decision.json",dict(loss=loss.tolist(),exact=exact.tolist(),advance=bool(loss[1]<loss[0]),
         hashes={str(checkpoint(s).relative_to(data.ROOT)):league.v1.filehash(checkpoint(s)) for s in data.SEEDS}))
    print(loss,exact,loss[1]<loss[0],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","decision"));p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args();data.init()
    if a.stage=="fit":exp.pool(train,list(data.SEEDS),a.jobs)
    else:decision()

