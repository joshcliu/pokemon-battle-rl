"""Warm-start a contextual command-pair scorer from paired simulator outcomes."""
import argparse
import functools
import gzip
import json
import os
import pickle

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.distributions import Categorical
from unittest.mock import patch

import mb_benchmark_league as league
import mb_expert_iteration as ei
import mb_pair_policy as parent
import mb_training_returns as data
from mb_counterfactual import JointAdvantage
from mb_joint_mechanics_ppo import joint
from mb_mechanics_es import FEATURES
from mb_roster_ppo import batch
from train_mb_pair_ppo import init

GAIN=10.
ORIGINAL=league.battle_policy

class GroundedScorer(nn.Module):
    def __init__(self,ex):
        super().__init__()
        self.commands=JointAdvantage(ex.embed_len)
        self.mechanics=nn.Sequential(nn.Linear(len(FEATURES),48),nn.Tanh(),nn.Linear(48,1))
        nn.init.zeros_(self.mechanics[-1].weight)
        nn.init.zeros_(self.mechanics[-1].bias)

    def forward(self,obs,ids,features,ex):
        return self.commands(obs,ids,ex)+self.mechanics(features).squeeze(-1)

def checkpoint(seed,update):
    return data.RUN/"models"/f"seed-{seed}"/f"update-{update}.pt"

def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value,tmp);tmp.replace(path)

class Actor(parent.Actor):
    def __init__(self,seed):
        super().__init__(seed,"control")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(563211+seed)
            self.scorer=GroundedScorer(self.backbone.base.pi_features_extractor)

def load(seed,update):
    m=Actor(seed)
    state=torch.load(checkpoint(seed,update),weights_only=True,map_location="cpu")
    assert (state["seed"],state["update"])==(seed,update)
    m.load_state_dict(state["model"],strict=True)
    return m.eval()

def frame(model,raw,view,seed):
    mask=torch.as_tensor(raw["action_mask"])[None]
    first=mask[0,:107].nonzero().flatten()
    second=model.backbone.base._update_mask(mask.expand(len(first),-1),first[:,None])[:,107:]
    i,j=second.nonzero(as_tuple=True)
    pairs=torch.stack((first[i],j),1)
    phi=ei.mechanics(view,pairs).astype(np.float32)
    return raw,pairs,torch.from_numpy((phi@ei.fitted(seed)).astype(np.float32)),phi

def probabilities(model,frames,temperature=parent.TEMPERATURE):
    base,value,ids=joint(model.backbone,[f[:3] for f in frames],1.)
    obs=torch.from_numpy(np.stack([f[0]["observation"] for f in frames])).float()
    features=pad_sequence([torch.from_numpy(f[3]) for f in frames],batch_first=True)
    pred=model.scorer(obs,ids,features,model.backbone.base.pi_features_extractor)
    return Categorical(logits=(base.logits+GAIN*pred)/temperature),value,ids

@functools.lru_cache(maxsize=4)
def trained(seed,update):
    return load(seed,update).requires_grad_(False)

def policy(seed,own,foe,mode,update):
    model=trained(seed,update)
    choose=ORIGINAL(mode,seed,own,foe,"candidate")
    def act(match,view,obs):
        def distribution(_,raw):
            pairs,logp=parent.ARCHIVED_DISTRIBUTION(model.backbone,raw)
            phi=torch.from_numpy(ei.mechanics(view,pairs).astype(np.float32))[None]
            q=model.scorer(raw["observation"],pairs[None],phi,model.backbone.base.pi_features_extractor)[0]
            return pairs,(logp+GAIN*q).log_softmax(0)
        with patch.object(ei,"distribution",distribution):
            return choose(match,view,obs)
    return act

def dataset(games):
    variables=("obs","actions","features","draws","validation","logp")
    arrays={k:[] for k in variables}
    for i in range(games):
        with gzip.open(data.path(i),"rb") as f:game=pickle.load(f)
        for row in game["rows"]:
            valid=np.isfinite(row["outcomes"][:,:,0]).all(axis=0)
            if valid.sum()<2:continue
            actions=row["actions"][valid];n=len(actions)
            def pad(x,v):
                sizes=[(0,data.WIDTH-n)]+[(0,0)]*(x.ndim-1)
                return np.pad(x,sizes,constant_values=v)
            arrays["obs"].append(row["obs"]);arrays["actions"].append(pad(actions,0))
            arrays["features"].append(pad(row["mechanics"][valid],0))
            arrays["draws"].append(pad(row["outcomes"][:,valid,0].T.copy(),np.nan))
            arrays["logp"].append(pad(row["logp"][valid],-np.inf))
            arrays["validation"].append(game["validation"])
    return {k:torch.as_tensor(np.stack(v)) for k,v in arrays.items()}

def objective(model,d,ix):
    ex=model.backbone.base.pi_features_extractor
    pred=model.scorer(d["obs"][ix],d["actions"][ix].long(),d["features"][ix],ex)
    target=d["draws"][ix].mean(2)
    valid=target.isfinite()
    target=target.nan_to_num()
    n=valid.sum(1,keepdim=True)
    def center(x):
        return x-(x*valid).sum(1,keepdim=True)/n
    loss=((center(pred)-center(target)).square()*valid).sum(1)/n.flatten()
    return loss,pred,target,valid

def fit(seed,d,games):
    dest=checkpoint(seed,0)
    if dest.exists():return
    model=Actor(seed)
    optimizer=torch.optim.AdamW(model.scorer.parameters(),lr=.001,weight_decay=.003)
    rng=torch.Generator().manual_seed(230529+seed)
    train=(~d["validation"]).nonzero().flatten()
    valid=d["validation"].nonzero().flatten()
    best=float("inf");logs=[];selected=None;epoch_kept=0
    w=torch.as_tensor(ei.fitted(seed),dtype=torch.float32)
    for epoch in range(17):
        if epoch:
            for ix in train[torch.randperm(len(train),generator=rng)].split(64):
                loss,*_=objective(model,d,ix)
                optimizer.zero_grad();loss.mean().backward()
                nn.utils.clip_grad_norm_(model.scorer.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
        total=gain=0.
        with torch.no_grad():
            for ix in valid.split(128):
                losses,q,target,mask=objective(model,d,ix)
                base=d["logp"][ix]+d["features"][ix]@w
                rank=(base+GAIN*q).masked_fill(~mask,-torch.inf).argmax(1,keepdim=True)
                baseline=base.masked_fill(~mask,-torch.inf).argmax(1,keepdim=True)
                gain+=float((target.gather(1,rank)-target.gather(1,baseline)).sum())/2
                total+=float(losses.sum())
        metric=total/len(valid)
        logs.append(dict(epoch=epoch,mse=metric,estimated_win_gain_vs_parent=gain/len(valid)))
        if metric<best:
            best=metric;epoch_kept=epoch
            selected={k:v.detach().clone() for k,v in model.scorer.state_dict().items()}
    model.scorer.load_state_dict(selected)
    atomic(dest,dict(seed=seed,update=0,model=model.state_dict(),epoch=epoch_kept))
    league.v1.save(data.OUT/f"warmstart-{seed}.json",dict(games=games,train_positions=len(train),
                   validation_positions=len(valid),epoch=epoch_kept,logs=logs))
    print("seed",seed,"epoch",epoch_kept,logs[epoch_kept],flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--games",type=int,default=data.GAMES)
    args=ap.parse_args();init();torch.set_num_threads(2)
    assert args.games==data.GAMES
    league.write_locked(data.OUT/"inputs.json",dict(
        source={p:league.v1.filehash(league.ROOT/p) for p in ("scripts/mb_grounded_joint.py",
            "simulator/training_action_returns.cjs","scripts/mb_training_returns.py",
            "scripts/mb_counterfactual.py","results/"+data.NAME+"/protocol.md",
            "results/sketch5-mb-search-policy-ppo/teams.json")},
        data=league.v1.filehash(data.OUT/f"data-{args.games}.json"),gain=GAIN))
    d=dataset(args.games)
    for seed in parent.SEEDS:fit(seed,d,args.games)

if __name__=="__main__":main()

