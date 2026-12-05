"""Train public transformer action encoders with and without a joint move interaction."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

import mb_transformer_reply_data as tokens
import train_mb_joint_response as fixed

base=fixed.base
data=tokens.data
ARMS={"tokenunary":"unary","tokenjoint":"joint"}
EPOCHS=12
RANK=8


def filename(seed,arm):return tokens.RUN/f"{arm}-{seed}.pt"


class MovePair(nn.Module):
    def __init__(self,joint):
        super().__init__()
        ex=tokens.players()[0].policy.pi_features_extractor
        self.joint=joint
        self.register_buffer("vocab",ex.move_embed.weight.detach().clone(),persistent=False)
        self.board=nn.Sequential(nn.LayerNorm(ex.pokemon_proj.out_features),nn.Linear(ex.pokemon_proj.out_features,24),nn.Tanh())
        self.move=nn.Linear(self.vocab.shape[1],16)
        self.kind=nn.Embedding(4,6)
        self.encode=nn.Sequential(nn.Linear(4*24+16+6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh())
        self.unary=nn.Linear(32,1)
        self.left=nn.Linear(32,RANK)
        self.right=nn.Linear(32,RANK)
        nn.init.zeros_(self.unary.weight);nn.init.zeros_(self.unary.bias)
        nn.init.zeros_(self.right.weight);nn.init.zeros_(self.right.bias)

    def forward(self,tokens,slots,moveids,ids):
        leading=ids.shape[:-2]
        l=ids.shape[-1]
        h=self.board(tokens.float().reshape(-1,13,tokens.shape[-1]))
        h=torch.cat((h,torch.zeros_like(h[:,:1])),dim=1)
        s=slots.reshape(-1,4).long()
        vocab=moveids.reshape(-1,6,4).long()
        ar=torch.arange(len(h),device=h.device)
        active=h[ar[:,None],s]
        target=torch.stack((active[:,1],active[:,0],h[:,13],active[:,2],active[:,3]),1)
        encoded=[]
        for slot,all_ids in enumerate(ids.reshape(-1,2,l).unbind(1)):
            act=all_ids.long().clamp_min(0)
            moves=act>=7
            sw=(act>=1)&(act<=6)
            k=sw.long()+2*moves.long()+(act>=27).long()
            which_move=((act-7).clamp_min(0)%20)//5
            group=vocab[ar,(s[:,slot]-1).clamp(0,5)]
            move_id=group.gather(1,which_move)
            m=self.move(self.vocab[move_id])*moves[...,None]
            t=target[ar[:,None],(act-7)%5]*moves[...,None]+h[ar[:,None],act.clamp(0,6)]*sw[...,None]
            fixed_parts=[v[:,None].expand(-1,l,-1) for v in (h[:,0],active[:,slot],active[:,1-slot])]
            encoded.append(self.encode(torch.cat([*fixed_parts,t,m,self.kind(k)],dim=-1)))
        a,b=encoded
        un=torch.stack((self.unary(a).squeeze(-1),self.unary(b).squeeze(-1)),1)
        return (2*(un/2).tanh()).reshape(*leading,2,l),self.left(a).reshape(*leading,l,RANK),self.right(b).reshape(*leading,l,RANK)


def fitted(seed,arm):
    state=torch.load(filename(seed,arm),map_location="cpu",weights_only=True)
    assert state["seed"]==seed and state["arm"]==arm
    model=MovePair(arm=="tokenjoint")
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def bank(seed,device):
    result=base.bank()
    result["z"]=fixed.logits(result,seed)
    del result["x"],result["prior"]
    summary=data.read(tokens.OUT/"tokens.json")["games"]
    records=[]
    for row in summary:
        p=tokens.path(row,row["rep"])
        assert data.league.v1.filehash(p)==row["sha256"]
        rec=data.load_gzip(p)["rows"]
        assert len(rec)==row["rows"]
        records.extend(rec)
    assert len(records)==len(result["z"])
    for key in ("tokens","slots","moves"):
        result[key]=torch.from_numpy(np.stack([r[key] for r in records]))
    return {k:v.to(device) for k,v in result.items()}


def predicted(model,b,ix,all_pairs=False):
    ids=b["ids"][ix];y=b["y"][ix];z=b["z"][ix]
    u,left,right=model(b["tokens"][ix],b["slots"][ix],b["moves"][ix],ids)
    scores=z+u
    pa=base.masked_probs(scores[:,:,0],ids[:,:,0]>=0)
    observed=ids[:,:,0]==y[:,None,0,None]
    if all_pairs:
        ok=(ids[:,:,1,None,:]>=0)&base.compatible(ids[:,:,0,:,None],ids[:,:,1,None,:])
        coupling=((left@right.transpose(-1,-2))/math.sqrt(RANK)).clamp(-2,2) if model.joint else 0.
        pb=base.masked_probs(scores[:,:,1,None,:]+coupling,ok)
        joint=pa[...,None]*pb
        codes=47*ids[:,:,0,:,None].long().clamp_min(0)+ids[:,:,1,None,:].long().clamp_min(0)
        distribution=z.new_zeros(len(ix),47*47)
        distribution.scatter_add_(1,codes.reshape(len(ix),-1),joint.reshape(len(ix),-1)/8)
        return distribution
    first=(pa*observed).sum(-1)
    ok=(ids[:,:,1]>=0)&base.compatible(y[:,None,0,None],ids[:,:,1])
    coupling=((left*observed[...,None]).sum(2)[:,:,None,:]*right).sum(-1)/math.sqrt(RANK)
    if not model.joint:coupling=torch.zeros_like(coupling)
    coupling=coupling.clamp(-2,2)
    pb=base.masked_probs(scores[:,:,1]+coupling,ok)
    p=(first*(pb*(ids[:,:,1]==y[:,None,1,None])).sum(-1)).mean(1)
    support=ids>=0
    regularizer=(u.square()*support).sum((1,2,3))/support.sum((1,2,3)).clamp_min(1)
    regularizer+=(coupling.square()*ok).sum((1,2))/ok.sum((1,2)).clamp_min(1)
    return p,regularizer


@torch.no_grad()
def measure(model,b,ix,full):
    weight=data.read(data.league.OUT/"weights.json")["weights"]
    scores=[]
    for ix0 in ix.split(32):
        p,_=predicted(model,b,ix0)
        y=b["y"][ix0];supported=b["support"][ix0]
        correct=torch.zeros_like(supported)
        if full:
            dense=predicted(model,b,ix0,True)
            target=(47*y[:,0]+y[:,1]).clamp(0,47*47-1)
            true=dense.gather(1,target[:,None]).flatten()
            torch.testing.assert_close(true[supported],p[supported],atol=2e-6,rtol=2e-5)
            correct=(dense.argmax(1)==target)&supported
        scores.extend(zip(b["op"][ix0].tolist(),supported.tolist(),(-p.clamp_min(1.e-20).log()).tolist(),correct.tolist(),strict=True))
    by={}
    for j,op in enumerate(data.league.OPPONENTS):
        rows=[r for r in scores if r[0]==j];ok=[r for r in rows if r[1]]
        by[op]=dict(n=len(rows),supported=len(ok),nll=np.mean([r[2] for r in ok]).item(),top1=np.mean([r[3] for r in rows]).item())
    return dict(by_opponent=by,weighted_nll=sum(weight[o]*v["nll"] for o,v in by.items()),
                weighted_top1=sum(weight[o]*v["top1"] for o,v in by.items()))


def optimize(b,ix,dev,seed,arm,epochs):
    device=b["ids"].device
    torch.manual_seed(107928+seed)
    m=MovePair(arm=="tokenjoint").to(device)
    optim=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.003)
    op=b["op"][ix]
    target=data.read(data.league.OUT/"weights.json")["weights"]
    weights=torch.tensor([target[o] for o in data.league.OPPONENTS],device=device)*len(ix)/op.bincount(minlength=5).clamp_min(1)
    rng=np.random.default_rng(271996+seed)
    history=[]
    for _ in range(epochs):
        for sub in np.array_split(rng.permutation(len(ix)),max(1,math.ceil(len(ix)/32))):
            indices=ix[torch.as_tensor(sub,device=device)]
            p,regularizer=predicted(m,b,indices)
            loss=((-p.clamp_min(1e-20).log()+.015*regularizer)*weights[b["op"][indices]]).mean()
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);optim.step()
        if dev is not None:history.append(measure(m,b,dev,False)["weighted_nll"])
    return m,history


def main(seed):
    data.init();torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    b=bank(seed,device)
    groups=[r for r in data.fixture_bank() if not r["validation"]]
    inner=data.read(data.OUT/f"prediction-{seed}.json")["internal_fixtures"]
    ids_cpu={k:b[k].cpu() for k in ("fixture","support")}
    rng=np.random.default_rng(185203+seed)
    draft=base.training_indices(ids_cpu,[r for r in groups if r["index"] not in inner],rng).to(device)
    refit=base.training_indices(ids_cpu,groups,rng).to(device)
    dev=torch.isin(b["fixture"],torch.tensor(inner,device=device)).nonzero().flatten()
    held=b["held"].nonzero().flatten()
    refs=(Path(__file__),Path(tokens.__file__),tokens.OUT/"protocol.md",tokens.OUT/"tokens.json",base.checkpoint(seed))
    data.league.write_locked(tokens.OUT/f"fit-inputs-{seed}.json",{str(f.relative_to(data.ROOT)):data.league.v1.filehash(f) for f in refs})
    for arm in ARMS:
        _,history=optimize(b,draft,dev,seed,arm,EPOCHS)
        best=int(np.argmin(history))+1
        m,_=optimize(b,refit,None,seed,arm,best)
        metrics=measure(m,b,held,True)
        dest=filename(seed,arm);temp=dest.with_suffix(f".{os.getpid()}.tmp")
        state={k:v.cpu() for k,v in m.state_dict().items()}
        torch.save(dict(seed=seed,arm=arm,model=state),temp);temp.replace(dest)
        data.league.v1.save(tokens.OUT/f"{arm}-{seed}.json",dict(seed=seed,arm=arm,epochs=best,inner_nll=history,
            validation=metrics,device=device,fit_rows=len(refit),checkpoint=data.league.v1.filehash(dest)))
        print(arm,seed,best,metrics["weighted_nll"],metrics["weighted_top1"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("seed",type=int,choices=data.SEEDS)
    main(ap.parse_args().seed)

