"""Offline value-based improvement of the round-2 transformer action prior."""
import argparse
import copy
import functools
import json
import os
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import mb_benchmark_league as league
import mb_expert_iteration as ei
from mb_archive_advantage_data import OUT,RUN,dest
from mb_counterfactual import JointAdvantage
from mb_pair_policy import ARCHIVED_DISTRIBUTION, SEEDS
from train_mb_pair_ppo import init

EPOCHS=8

def checkpoint(seed):
    return RUN/"models"/f"advantage-{seed}.pt"

@functools.lru_cache(maxsize=1)
def data():
    parts={}
    for s in SEEDS:
        for u in range(8):
            for k in range(64):
                with np.load(dest(s,u,k)) as pack:
                    for key in pack.files:parts.setdefault(key,[]).append(pack[key])
    return {key:torch.from_numpy(np.concatenate(arr)) for key,arr in parts.items()}

def objective(model,ex,d,idx,device):
    obs=d["obs"][idx].to(device,dtype=torch.float32)
    ids=d["actions"][idx].to(device,dtype=torch.long)
    adv=d["adv"][idx].to(device).clamp(-2,2)*.5
    r=d["target"][idx].to(device)*.5
    valid=torch.arange(4,device=device)[None]<d["valid"][idx].to(device)[:,None]
    pred=model(obs,ids,ex)
    absolute=(F.smooth_l1_loss(pred,adv,reduction="none")*valid).sum(1)/valid.sum(1)
    pairs=(valid[:,:,None]&valid[:,None,:]).triu(1)
    delta=r[:,:,None]-r[:,None,:]
    estimate=pred[:,:,None]-pred[:,None,:]
    contrast=F.smooth_l1_loss(estimate,delta,reduction="none")
    rel=(contrast*pairs).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
    return absolute,rel,pred

def train(seed,d,device):
    dst=checkpoint(seed)
    if dst.exists():return
    torch.manual_seed(76200+seed)
    ex=copy.deepcopy(ei.policy(seed,2).base.pi_features_extractor).to(device).eval().requires_grad_(False)
    model=JointAdvantage(ex.embed_len).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.003)
    # Keep entire fixtures together across behavior policies and use the held-back portion only for early stopping.
    valid=(d["sim"]*29989%10007)%8==0
    pool=(~valid).nonzero().flatten()
    paired=pool[d["valid"][pool]>1]
    test=valid.nonzero().flatten()
    rng=torch.Generator().manual_seed(87151+seed)
    best=float("inf");saved=None;logs=[]
    for epoch in range(EPOCHS+1):
        if epoch:
            model.train()
            for idx in pool[torch.randperm(len(pool),generator=rng)].split(192):
                matching=paired[torch.randint(len(paired),(64,),generator=rng)]
                x=torch.cat([idx,matching])
                absolute,rel,_=objective(model,ex,d,x,device)
                loss=absolute[:len(idx)].mean()+.70*rel[len(idx):].mean()
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        model.eval()
        sums=np.zeros(4)
        with torch.no_grad():
            for ix in test.split(256):
                absolute,rel,_=objective(model,ex,d,ix,device)
                sums+=[absolute.sum().item(),len(ix),rel.sum().item(),int((d["valid"][ix]>1).sum())]
        metric=sums[0]/sums[1]+.70*sums[2]/sums[3]
        logs.append(dict(epoch=epoch,validation=metric,advantage_loss=sums[0]/sums[1],matched_loss=sums[2]/sums[3]))
        if metric<best:
            best=metric
            saved={name:w.detach().cpu().clone() for name,w in model.state_dict().items()}
        print("seed",seed,"epoch",epoch,"validation",round(metric,5),flush=True)
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(seed=seed,model=saved,epoch=int(np.argmin([r["validation"] for r in logs]))),tmp)
    league.v1.save(OUT/f"fit-{seed}.json",dict(records=len(valid),heldout=len(test),matched_training=len(paired),logs=logs))
    tmp.replace(dst)

@functools.lru_cache(maxsize=4)
def trained(seed):
    ex=ei.policy(seed,2).base.pi_features_extractor
    model=JointAdvantage(ex.embed_len)
    ck=torch.load(checkpoint(seed),weights_only=True,map_location="cpu")
    assert ck["seed"]==seed
    model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False),ex

ORIGINAL=league.battle_policy

def policy(seed,own,foe,mode,scale):
    model,ex=trained(seed)
    choose=ORIGINAL(mode,seed,own,foe,"candidate")
    def act(match,view,obs):
        def distribution(backbone,raw):
            pairs,lp=ARCHIVED_DISTRIBUTION(backbone,raw)
            q=model(raw["observation"],pairs[None],ex)[0]
            return pairs,(lp+scale*q).log_softmax(0)
        with patch.object(ei,"distribution",distribution):
            return choose(match,view,obs)
    return act

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--device",default="cpu")
    args=ap.parse_args()
    init()
    device=torch.device(args.device)
    if device.type=="cuda":torch.cuda.set_per_process_memory_fraction(.06,device)
    else:torch.set_num_threads(3)
    league.write_locked(OUT/"fit-inputs.json",dict(script=league.v1.filehash(league.ROOT/"scripts/mb_archive_advantage.py"),
        data=league.v1.filehash(OUT/"data.json"),inputs=league.v1.filehash(OUT/"inputs.json"),epochs=EPOCHS))
    d=data()
    for seed in SEEDS:train(seed,d,device)

if __name__=="__main__":main()

