"""Train the rank-24 interaction with PPO and an optional paired terminal-outcome loss."""
import argparse
import functools
import gzip
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import mb_benchmark_league as league
import train_mb_pair_ppo as previous
from mb_joint_mechanics_ppo import joint
from mb_pair_outcome_data import OUT, RUN, TRAIN, file as branch_file, read
from mb_pair_policy import Actor, BLOCK, SEEDS, probabilities

ARMS = ("rate", "paired")
UPDATES = 8
BATCH = 32

def checkpoint(seed,arm,u):
    return RUN/"models"/f"{arm}-{seed}"/f"update-{u}.pt"

def load_actor(seed,arm,u):
    model=Actor(seed,"pair")
    if u:
        state=torch.load(checkpoint(seed,arm,u),map_location="cpu",weights_only=True)
        assert (state["seed"],state["arm"],state["update"])==(seed,arm,u)
        model.load_state_dict(state["model"])
    return model

@functools.lru_cache(maxsize=2)
def behavior(seed,arm,u):
    return load_actor(seed,arm,u).requires_grad_(False)

def shard_path(seed,arm,u,k):
    if u==0:
        return previous.RUN/"rollouts"/f"shared-{seed}"/f"0-{k}.pkl.gz"
    return RUN/"rollouts"/f"{arm}-{seed}"/f"{u}-{k}.pkl.gz"

def collect(task):
    with patch.object(previous,"rollout_path",shard_path),patch.object(previous,"behavior",behavior):
        previous.collect(task)

def frame(row,seed):
    return row["raw"],torch.from_numpy(row["pairs"]).long(),torch.from_numpy(row["biases"][seed]),row["semantic"]

@functools.lru_cache(maxsize=1)
def train_bank():
    return [r for r in (read(i) for i in range(TRAIN)) if "outcomes" in r]

def outcome_loss(model,rows,seed,weights,counts):
    frames=[frame(r,seed) for r in rows]
    with torch.no_grad():
        base,_,ids=joint(model.backbone,[f[:3] for f in frames],1.)
    semantic=torch.from_numpy(np.stack([f[3] for f in frames])).long()
    logits=base.logits+model.pair(base.probs,ids,semantic)
    choices=torch.tensor([r["choices"] for r in rows],dtype=torch.long)
    selected=logits.gather(1,choices)
    gap=selected[:,0]-selected[:,1]
    outcome=torch.tensor([r["outcomes"] for r in rows],dtype=torch.float32)
    diff=(outcome[:,0]-outcome[:,1])*.5
    importance=torch.tensor([weights[r["opponent"]]*sum(counts.values())/counts[r["opponent"]] for r in rows])
    return (importance[:,None]*(diff.clamp_min(0)*F.softplus(-gap[:,None])+(-diff).clamp_min(0)*F.softplus(gap[:,None]))).mean()

def fit(task):
    seed,arm,u=task
    dest=checkpoint(seed,arm,u+1)
    if dest.exists():
        return
    model=load_actor(seed,arm,u)
    opt=previous.optimizer(model)
    pair_ids={id(x) for x in model.pair.parameters()}
    heads=opt.param_groups[1]
    heads["params"]=[p for p in heads["params"] if id(p) not in pair_ids]
    opt.add_param_group({"params":list(model.pair.parameters()),"lr":.001})
    if u:
        opt.load_state_dict(torch.load(checkpoint(seed,arm,u),map_location="cpu",weights_only=True)["optimizer"])
    frames=[]; actions=[]; old=[]; adv=[]; targets=[]; opponents=[]; fixtures=[]
    for k in range(previous.SHARDS):
        with gzip.open(shard_path(seed,arm,u,k),"rb") as stream:
            data=pickle.load(stream)
        frames.extend(previous.decode(f) for f in data["frames"])
        actions.extend(data["actions"]);old.extend(data["old"]);adv.extend(data["adv"])
        targets.extend(data["returns"]);opponents.extend([data["opponent"]]*previous.HORIZON)
        fixtures.extend(data["episodes"])
    assert len(frames)==BLOCK
    actions=torch.tensor(actions); old=torch.tensor(old)
    adv=torch.tensor(np.asarray(adv),dtype=torch.float32); targets=torch.tensor(np.asarray(targets),dtype=torch.float32)
    mix=json.loads((league.OUT/"weights.json").read_text())["weights"]
    decision_counts={op:opponents.count(op) for op in league.OPPONENTS}
    weights=torch.tensor([mix[op]*BLOCK/decision_counts[op] for op in opponents],dtype=torch.float32)
    adv=adv-(weights*adv).mean()
    adv=adv/((weights*adv.square()).mean().sqrt()+1.e-8)
    if arm=="paired":
        bank=train_bank()
        counts={op:sum(r["opponent"]==op for r in bank) for op in league.OPPONENTS}
    with torch.no_grad():
        for idx in torch.arange(BLOCK).split(BATCH):
            dist,_,_=probabilities(model,[frames[i] for i in idx.tolist()])
            torch.testing.assert_close(dist.log_prob(actions[idx]),old[idx],atol=.0003,rtol=.0001)
    rng=torch.Generator().manual_seed(12199+u*17+seed)
    aux_rng=np.random.default_rng([62016,u,seed])
    aux_losses=[]; kl=[]
    for _ in range(2):
        for idx in torch.randperm(BLOCK,generator=rng).split(BATCH):
            dist,value,_=probabilities(model,[frames[i] for i in idx.tolist()])
            delta=dist.log_prob(actions[idx])-old[idx]
            ratio=delta.exp()
            pg=torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx])
            loss=(weights[idx]*(-pg+.5*(value-targets[idx]).square()-.002*dist.entropy())).mean()
            if arm=="paired":
                rows=[bank[i] for i in aux_rng.integers(len(bank),size=BATCH)]
                aux=outcome_loss(model,rows,seed,mix,counts)
                loss=loss+.5*aux
                aux_losses.append(float(aux.detach()))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            kl.append(float((ratio.detach()-1-delta.detach()).mean()))
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(seed=seed,arm=arm,update=u+1,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
    league.v1.save(OUT/"training"/f"{arm}-{seed}-{u+1}.json",
                   dict(seed=seed,arm=arm,steps=(u+1)*BLOCK,kl=float(np.mean(kl)),
                        aux_loss=float(np.mean(aux_losses)) if aux_losses else None,fixtures=fixtures))
    tmp.replace(dest)
    print(arm,seed,(u+1)*BLOCK,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=48)
    args=ap.parse_args()
    previous.init()
    assert (RUN/"branches.status").read_text().strip()=="0"
    bank_files=[branch_file(i) for i in range(TRAIN)]
    source=league.ROOT/"scripts"
    parents={str(s):league.v1.filehash(league.ROOT/f"runs/sketch5-mb-expert-iteration/round-2/policy-{s}.pt") for s in SEEDS}
    assert parents==json.loads((previous.OUT/"inputs.json").read_text())["parent"]
    league.write_locked(OUT/"inputs.json",dict(branches=[league.v1.filehash(p) for p in bank_files],
        protocol=league.v1.filehash(OUT/"protocol.md"),league=league.v1.filehash(league.OUT/"protocol.json"),
        weights=league.v1.filehash(league.OUT/"weights.json"),parents=parents,
        previous_input=league.v1.filehash(previous.OUT/"inputs.json"),
        scripts={p:league.v1.filehash(source/p) for p in ("train_mb_pair_outcomes.py","mb_pair_outcome_data.py",
                 "mb_pair_policy.py","train_mb_pair_ppo.py","mb_pair_forecast_compat.py")}))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=previous.init) as pool:
        for u in range(UPDATES):
            tasks=[(s,a,u) for s in SEEDS for a in ARMS if not checkpoint(s,a,u+1).exists()]
            collect_tasks=[(s,a,u,k) for s,a,_ in tasks for k in range(previous.SHARDS) if not shard_path(s,a,u,k).exists()]
            if u==0:
                assert not collect_tasks
            collect_tasks.sort(key=lambda t:(-((u+t[3])%5),t[3],t[0],t[1]))
            list(pool.map(collect,collect_tasks))
            list(pool.map(fit,tasks))
            print("Completed",BLOCK*(u+1),"on-policy decisions in each arm and seed",flush=True)

if __name__=="__main__":main()

