"""Jointly fine-tune the pretrained actor and its contextual command scorer with terminal PPO."""
import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
import torch

import mb_contextual_credit as warm
import mb_grounded_joint as previous
import mb_pair_policy as parent
import train_mb_grounded_joint as first
import train_mb_pair_ppo as ppo
import train_mb_search_policy_ppo as wide
from mb_training_forecast_mask import install

def init():
    ppo.init();install(warm.data.RUN)

class Scorer(warm.ContextualPair):
    def forward(self,raw,ids,phi,ex):
        values=super().forward(warm.contextual(ex,raw),raw,ids,phi,ex)
        return values*(warm.BETA/previous.GAIN)

def checkpoint(seed,u):
    return warm.data.RUN/"joint-ppo"/f"seed-{seed}"/f"update-{u}.pt"

def model(seed,u):
    actor=parent.Actor(seed,"control")
    actor.scorer=Scorer(actor.backbone.base.pi_features_extractor)
    if u:
        ck=torch.load(checkpoint(seed,u),weights_only=True,map_location="cpu")
        assert (ck["seed"],ck["arm"],ck["update"])==(seed,"context",u)
        actor.load_state_dict(ck["model"],strict=True)
    else:
        ck=torch.load(warm.checkpoint(seed),weights_only=True,map_location="cpu")
        assert ck["seed"]==seed
        actor.scorer.load_state_dict(ck["model"],strict=True)
    return actor.eval()

@functools.lru_cache(maxsize=4)
def behavior(seed,u):return model(seed,u).requires_grad_(False)

def policy(seed,own,foe,mode,u):
    with patch.object(previous,"trained",behavior):
        return previous.policy(seed,own,foe,mode,u)

def path(seed,arm,u,k):return warm.data.RUN/"ppo-rollouts"/f"seed-{seed}"/f"{u}-{k}.pkl.gz"

def run(task,fit):
    # Reuse the exact tournaments, seeds, opponents, step budget, PPO optimizer and native preview
    # of the previous grounded-scorer PPO. The learned command scorer and its pretraining change.
    bindings={"load":lambda s,_,u:model(s,u),"checkpoint":lambda s,_,u:checkpoint(s,u),
              "behavior":lambda s,_,u:behavior(s,u),"rollout_path":path,"frame":previous.frame,
              "probabilities":previous.probabilities,"setup":first.setup,"OUT":warm.data.OUT}
    with ExitStack() as stack:
        for name,val in bindings.items():stack.enter_context(patch.object(ppo,name,val))
        if fit:ppo.fit(task)
        else:ppo.collect(task)

def collect(task):run(task,False)
def fit(task):run(task,True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=16);ap.add_argument("--steps",type=int,choices=(4096,16384),default=4096)
    args=ap.parse_args();init()
    warm.league.write_locked(warm.data.OUT/"ppo-inputs.json",dict(source=warm.league.v1.filehash(warm.league.ROOT/"scripts/train_mb_contextual_pair.py"),
        warmstart={s:warm.league.v1.filehash(warm.checkpoint(s)) for s in parent.SEEDS},
        team_pool=warm.league.v1.filehash(wide.OUT/"teams.json"),terminal_reward=True))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for u in range(args.steps//ppo.BLOCK):
            seeds=[s for s in parent.SEEDS if not checkpoint(s,u+1).exists()]
            jobs=[(s,"context",u,k) for k in range(ppo.SHARDS) for s in seeds if not path(s,"context",u,k).exists()]
            jobs.sort(key=lambda t:(-((u+t[3])%5),t[3],t[0]))
            list(pool.map(collect,jobs));list(pool.map(fit,[(s,"context",u) for s in seeds]))
            print("all seeds",(u+1)*ppo.BLOCK,flush=True)

if __name__=="__main__":main()

