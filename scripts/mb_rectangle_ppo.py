"""Fit two PPO challengers on identical positions with eight terminal rollouts per label."""
import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import mb_benchmark_league as league
import mb_pair_policy as policies
import train_mb_pair_ppo as rollout
import train_mb_pair_outcomes as trainer
from mb_joint_mechanics_ppo import joint
from mb_rectangle_data import OUT,RUN,bank

ARMS=("two","four")

def ckpt(seed,arm,update):
    return RUN/"models"/f"{arm}-{seed}"/f"update-{update}.pt"

def shard(seed,arm,u,k):
    if u==0:
        return rollout.RUN/"rollouts"/f"shared-{seed}"/f"0-{k}.pkl.gz"
    return RUN/"rollouts"/f"{arm}-{seed}"/f"{u}-{k}.pkl.gz"

def actor(seed,arm,u):
    model=policies.Actor(seed,"pair")
    if u:
        state=torch.load(ckpt(seed,arm,u),map_location="cpu",weights_only=True)
        assert (state["seed"],state["arm"],state["update"])==(seed,"paired",u)
        model.load_state_dict(state["model"])
    return model

@functools.lru_cache(maxsize=2)
def behavior(seed,arm,u):
    return actor(seed,arm,u).requires_grad_(False)

def collect(task):
    with patch.object(rollout,"rollout_path",shard),patch.object(rollout,"behavior",behavior):
        rollout.collect(task)

def factorial_loss(model,rows,seed,weights,counts):
    frames=[trainer.frame(r,seed) for r in rows]
    with torch.no_grad():
        base,_,ids=joint(model.backbone,[f[:3] for f in frames],1.)
    semantic=torch.from_numpy(np.stack([f[3] for f in frames])).long()
    logits=base.logits+model.pair(base.probs,ids,semantic)
    choices=torch.tensor([r["rectangle"]["ids"] for r in rows],dtype=torch.long)
    # Rows are (A,B), (a,B), (A,b), (a,b). Both control and treatment use 8 games.
    values=logits.gather(1,choices)
    margins=values[:,::2]-values[:,1::2]
    outcomes=torch.tensor([[x[:2] for x in r["rectangle"]["outcomes"]] for r in rows],dtype=torch.float32)
    signed=(outcomes[:,::2]-outcomes[:,1::2])*.5
    margin=margins.unsqueeze(-1)
    ranking=(signed.clamp_min(0)*F.softplus(-margin)+(-signed).clamp_min(0)*F.softplus(margin)).mean((1,2))
    interaction=signed.mean(-1)
    # The scale converts a 0.25 change in win probability into a one-logit contrast.
    target=4*(interaction[:,0]-interaction[:,1])
    contrast=F.smooth_l1_loss(margins[:,0]-margins[:,1],target,reduction="none")
    w=torch.tensor([weights[r["opponent"]]*sum(counts.values())/counts[r["opponent"]] for r in rows])
    return (w*(ranking+.25*contrast)).mean()

def fit(task):
    seed,arm,u=task
    def checkpoint(s,tag,t):
        assert tag=="paired"
        return ckpt(s,arm,t)
    def path(s,tag,t,k):
        assert tag=="paired"
        return shard(s,arm,t,k)
    with ExitStack() as stack:
        for name,fn in (("checkpoint",checkpoint),("shard_path",path),("train_bank",bank),("OUT",OUT/arm)):
            stack.enter_context(patch.object(trainer,name,fn))
        if arm=="four":
            stack.enter_context(patch.object(trainer,"outcome_loss",factorial_loss))
        trainer.fit((seed,"paired",u))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=42)
    args=ap.parse_args()
    rollout.init()
    assert (RUN/"branches.status").read_text().strip()=="0"
    rows=bank()
    assert len(rows)>0
    league.write_locked(OUT/"training-inputs.json",dict(protocol=league.v1.filehash(OUT/"protocol.md"),
            source=league.v1.filehash(league.ROOT/"scripts/mb_rectangle_ppo.py"),
            prior_inputs=league.v1.filehash(trainer.OUT/"inputs.json"),
            roots=[r["index"] for r in rows],rows=len(rows),rollouts_per_root=8))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=rollout.init) as pool:
        for u in range(trainer.UPDATES):
            tasks=[(s,a,u) for s in policies.SEEDS for a in ARMS if not ckpt(s,a,u+1).exists()]
            needed=[(s,a,u,k) for s,a,_ in tasks for k in range(rollout.SHARDS) if not shard(s,a,u,k).exists()]
            assert u or not needed
            needed.sort(key=lambda x:(-((u+x[3])%5),x[3],x[0],x[1]))
            list(pool.map(collect,needed))
            list(pool.map(fit,tasks))
            print("both arms",(u+1)*policies.BLOCK,flush=True)

if __name__=="__main__":main()

