"""Teach a joint-command head on actual contextual Pokémon tokens and matched terminal outcomes."""
import functools
import gzip
import pickle
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import mb_benchmark_league as league
import mb_context_credit_data as data
import mb_expert_iteration as ei
import mb_grounded_joint as previous
import mb_pair_policy as parent
import mb_reliable_pair_credit as pilot
from train_mb_pair_ppo import init

BETA=8.
ORIGINAL=league.battle_policy

def contextual(ex,raw):
    # Capture the same tokens the published encoder uses to produce its pooled actor representation.
    output=[]
    with ex.pokemon_encoder.register_forward_hook(lambda _m,_x,y:output.append(y)):
        ex({"observation":raw})
    assert len(output)==1
    return output[0]

class ContextualPair(nn.Module):
    def __init__(self,ex):
        super().__init__()
        from vgc_bench.src.utils import glob_obs_len,side_obs_len
        self.start=glob_obs_len+side_obs_len
        width=ex.pokemon_proj.out_features
        self.token=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,48),nn.Tanh())
        self.kind=nn.Embedding(7,8)
        self.single=nn.Sequential(nn.Linear(48*2+ex.embed_len+8,64),nn.Tanh())
        self.joint=nn.Sequential(nn.Linear(64*2+48+len(previous.FEATURES),96),nn.Tanh(),nn.Linear(96,1))
        nn.init.zeros_(self.joint[-1].weight);nn.init.zeros_(self.joint[-1].bias)

    def forward(self,tokens,raw,pairs,phi,ex):
        h=self.token(tokens);mons=h[:,1:]
        raw=raw.reshape(len(raw),12,-1)
        slots=raw[:,:,-9:-7].transpose(1,2)
        own=slots[:,:,:6]@mons[:,:6];foe=slots[:,:,6:]@mons[:,6:]
        move_ids=raw[:,:6,self.start+2:self.start+6].long()
        moves=torch.einsum("bsk,bkmw->bsmw",slots[:,:,:6],ex.move_embed(move_ids))
        targets=torch.stack([own[:,1],own[:,0],torch.zeros_like(own[:,0]),foe[:,0],foe[:,1]],dim=1)
        ix=torch.arange(len(raw))[:,None]
        encoded=[]
        for slot in (0,1):
            action=pairs[:,:,slot].long()
            kind=torch.where(action<7,(action>0).long(),2+(action-7)//20)
            target=torch.where((kind==1)[:,:,None],mons[ix,(action-1).clamp(0,5)],targets[ix,(action-7)%5])
            move=moves[:,slot][ix,((action-7).clamp_min(0)%20)//5]
            encoded.append(self.single(torch.cat([own[:,slot,None].expand(-1,action.shape[1],-1),
                  target*(kind>0)[:,:,None],move*(kind>=2)[:,:,None],self.kind(kind)],dim=-1)))
        a,b=encoded
        return self.joint(torch.cat([a+b,a*b,h[:,0,None].expand(-1,a.shape[1],-1),phi],dim=-1)).squeeze(-1)

def checkpoint(seed):return data.RUN/"models"/f"context-{seed}.pt"

def dataset():
    items=[]
    for study in (pilot,data):
        for i in range(study.GAMES):
            with gzip.open(study.path(i),"rb") as f:g=pickle.load(f)
            for root in g["rows"]:
                if len(root["actions"])!=4:continue
                outcome=root["outcomes"][:,:,0]
                valid=np.isfinite(outcome).all(1)
                if valid.sum()<8:continue
                items.append((root["obs"],root["actions"],root["mechanics"],root["logp"],
                              (outcome[valid].mean(0)+1)/2,g["validation"],g["seed"],g["sim"]))
    fields=("obs","actions","phi","parent","target","val","seed","game")
    return {name:torch.as_tensor(np.stack(values)) for name,values in zip(fields,zip(*items),strict=True)}

def fit(seed,d):
    dest=checkpoint(seed)
    if dest.exists():return
    torch.manual_seed(933169+seed)
    ex=ei.policy(seed,2).base.pi_features_extractor.eval().requires_grad_(False)
    model=ContextualPair(ex)
    with torch.no_grad():tokens=torch.cat([contextual(ex,x) for x in d["obs"].split(64)])
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.003)
    train=(~d["val"]).nonzero().flatten();valid=d["val"].nonzero().flatten()
    rng=torch.Generator().manual_seed(78931+seed)
    # The archived log probability belongs to the policy that actually collected the fixture.
    bias=torch.stack([torch.tensor(ei.fitted(int(s)),dtype=torch.float32) for s in d["seed"]])
    base=d["parent"]+(d["phi"]*bias[:,None,:]).sum(2)
    def loss(ix):
        q=model(tokens[ix],d["obs"][ix],d["actions"][ix],d["phi"][ix],ex)
        y=d["target"][ix]
        centered=lambda x:x-x.mean(1,keepdim=True)
        mse=(centered(q)-centered(y)).square().mean(1)
        predicted=base[ix]+BETA*q
        teacher=(base[ix]+BETA*y).softmax(1)
        kl=F.kl_div(predicted.log_softmax(1),teacher,reduction="none").sum(1)
        return mse+.035*kl,predicted
    best=float("inf");saved=None;logs=[]
    for epoch in range(17):
        if epoch:
            for ix in train[torch.randperm(len(train),generator=rng)].split(48):
                obj,_=loss(ix);opt.zero_grad();obj.mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            total=gain=changes=0.
            for ix in valid.split(128):
                obj,rank=loss(ix)
                a=rank.argmax(1,keepdim=True);b=base[ix].argmax(1,keepdim=True)
                gain+=float((d["target"][ix].gather(1,a)-d["target"][ix].gather(1,b)).sum())
                changes+=int((a!=b).sum());total+=float(obj.sum())
        metric=total/len(valid)
        logs.append(dict(epoch=epoch,loss=metric,branch_gain=gain/len(valid),changes=changes))
        if metric<best:
            best=metric;saved={k:v.detach().clone() for k,v in model.state_dict().items()}
    epoch=int(np.argmin([r["loss"] for r in logs]))
    previous.atomic(dest,dict(model=saved,seed=seed,epoch=epoch))
    league.v1.save(data.OUT/f"fit-{seed}.json",dict(train=len(train),validation=len(valid),epoch=epoch,logs=logs))
    print(seed,epoch,logs[epoch],flush=True)

@functools.lru_cache(maxsize=4)
def trained(seed):
    backbone=ei.policy(seed,2)
    ex=backbone.base.pi_features_extractor
    ck=torch.load(checkpoint(seed),weights_only=True,map_location="cpu")
    assert ck["seed"]==seed
    model=ContextualPair(ex);model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False),ex

def policy(seed,own,foe,mode):
    q,ex=trained(seed)
    choose=ORIGINAL(mode,seed,own,foe,"candidate")
    def act(match,view,obs):
        def distribution(backbone,raw):
            pairs,lp=parent.ARCHIVED_DISTRIBUTION(backbone,raw)
            phi=torch.from_numpy(ei.mechanics(view,pairs).astype(np.float32))[None]
            tokens=contextual(ex,raw["observation"])
            values=q(tokens,raw["observation"],pairs[None],phi,ex)[0]
            return pairs,(lp+BETA*values).log_softmax(0)
        with patch.object(ei,"distribution",distribution):return choose(match,view,obs)
    return act

if __name__=="__main__":
    init();torch.set_num_threads(2)
    league.write_locked(data.OUT/"fit-inputs.json",dict(source=league.v1.filehash(Path(__file__)),
          branch_files=[league.v1.filehash(p) for p in (data.OUT/"data.json",pilot.OUT/"signal.json")],beta=BETA))
    d=dataset()
    for s in parent.SEEDS:fit(s,d)

