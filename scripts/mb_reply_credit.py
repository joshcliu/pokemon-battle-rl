"""Measure whether a pretrained public board representation predicts both opposing commands."""
import functools
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import mb_contextual_credit as context
import mb_reply_credit_data as data
from mb_grounded_joint import atomic
from train_mb_pair_ppo import init
from train_mb_search_policy_ppo import rosters

class ReplyHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,48),nn.Tanh())
        self.out=nn.Sequential(nn.Linear(48*5,80),nn.Tanh(),nn.Linear(80,len(data.KINDS)))

    def forward(self,tokens,raw):
        x=self.project(tokens)
        slots=raw.view(len(raw),12,-1)[:,:,-9:-7].transpose(1,2)
        own=slots[:,:,:6]@x[:,1:7];foe=slots[:,:,6:]@x[:,7:]
        outputs=[]
        for j in (0,1):
            features=torch.cat([x[:,0],foe[:,j],foe[:,1-j],own[:,0],own[:,1]],dim=1)
            outputs.append(self.out(features))
        return torch.stack(outputs,dim=1)

def dataset():
    teams=np.random.default_rng(20267920).permutation(sorted(rosters()))
    reserve={Path(x).stem for x in teams[:64]}
    store=[]
    for s in data.source.parent.SEEDS:
        for u in range(2):
            for k in range(data.source.SHARDS):
                labels=json.loads(data.path(s,u,k).read_text())
                with gzip.open(data.source.shard(s,u,k),"rb") as f:r=pickle.load(f)
                for t,frame in zip(labels,r["fs"],strict=True):
                    if t["labels"] is None:continue
                    held=sum(name in reserve for name in (t["own"],t["foe"]))
                    if held==1:continue
                    store.append((frame[0]["observation"],t["labels"],held==2,t["sim"],data.league.OPPONENTS.index(t["op"])))
    return [torch.as_tensor(np.stack(x)) for x in zip(*store)]

def checkpoint(seed):return data.RUN/"models"/f"reply-{seed}.pt"

def fit(seed,values):
    file=checkpoint(seed)
    if file.exists():return
    obs,y,held,sim,op=values
    train=(~held).nonzero().flatten();valid=held.nonzero().flatten()
    assert len(train)>1000 and len(valid)>30 and not set(sim[train].tolist()).intersection(sim[valid].tolist())
    ex=context.ei.policy(seed,2).base.pi_features_extractor.eval().requires_grad_(False)
    with torch.no_grad():tokens=torch.cat([context.contextual(ex,x) for x in obs.split(64)])
    torch.manual_seed(178864+seed)
    net=ReplyHead(ex.pokemon_proj.out_features)
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.003)
    gen=torch.Generator().manual_seed(193422+seed)
    freq=F.one_hot(y[train],num_classes=len(data.KINDS)).float().sum(0)+1
    freq=freq/freq.sum(-1,keepdim=True)
    stats=[]
    for epoch in range(7):
        if epoch:
            for ix in train[torch.randperm(len(train),generator=gen)].split(128):
                pred=net(tokens[ix],obs[ix])
                loss=F.cross_entropy(pred.reshape(-1,len(data.KINDS)),y[ix].flatten())
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            logp=torch.cat([net(tokens[ix],obs[ix]).log_softmax(-1) for ix in valid.split(128)])
            gold=y[valid];guess=logp.argmax(-1)
            is_attack=(gold==3)|(gold==4)
            targets=logp[:,:,3:5].argmax(-1)+3
            stats.append(dict(epoch=epoch,log_loss=float(-logp.gather(-1,gold[:,:,None]).mean()),
               accuracy=float((guess==gold).float().mean()),
               attack_target_accuracy=float((targets[is_attack]==gold[is_attack]).float().mean()) if is_attack.any() else None))
    baseline=freq.log()[None].expand(len(valid),-1,-1)
    truth=y[valid];v=truth.flatten().numpy()
    ref=baseline.argmax(-1)
    counts={}
    for j,kind in enumerate(data.KINDS):
        mask=truth==j
        counts[kind]=dict(count=int(mask.sum()),hits=int(((guess==truth)&mask).sum()),reference_hits=int(((ref==truth)&mask).sum()))
    result=dict(seed=seed,training=len(train),heldback=len(valid),heldback_fixtures=len(sim[valid].unique()),
          reference_log_loss=float(-baseline.gather(-1,truth[:,:,None]).mean()),reference_accuracy=float((ref==truth).float().mean()),
          attack_examples=int(is_attack.sum()),reference_attack_target_accuracy=float(((baseline[:,:,3:5].argmax(-1)+3)[is_attack]==truth[is_attack]).float().mean()),
          by_kind=counts,epochs=stats)
    atomic(file,dict(seed=seed,model=net.state_dict(),epochs=6))
    data.league.v1.save(data.OUT/f"fit-{seed}.json",result)
    print(seed,len(train),len(valid),result["reference_log_loss"],stats[-1],flush=True)

@functools.lru_cache(maxsize=4)
def trained(seed):
    ex=context.ei.policy(seed,2).base.pi_features_extractor
    m=ReplyHead(ex.pokemon_proj.out_features)
    ck=torch.load(checkpoint(seed),weights_only=True,map_location="cpu");assert ck["seed"]==seed
    m.load_state_dict(ck["model"]);return m.eval().requires_grad_(False)

if __name__=="__main__":
    init();torch.set_num_threads(2)
    data.league.write_locked(data.OUT/"fit-inputs.json",dict(source=data.league.v1.filehash(Path(__file__)),
        replay=data.league.v1.filehash(data.OUT/"coverage-64.json"),protocol=data.league.v1.filehash(data.OUT/"protocol.md"),epochs=6))
    values=dataset()
    for seed in data.source.parent.SEEDS:fit(seed,values)

