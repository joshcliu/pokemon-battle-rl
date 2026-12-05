"""Continue the branch-trained joint scorer and round-2 transformer together with on-policy PPO."""
import argparse
import functools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch

import mb_benchmark_league as league
import mb_grounded_joint as grounded
import mb_training_returns as data
import train_mb_pair_ppo as ppo
import train_mb_search_policy_ppo as large

def path(seed,arm,u,k):
    return data.RUN/"rollouts"/f"seed-{seed}"/f"{u}-{k}.pkl.gz"

def checkpoint(seed,arm,u):
    return grounded.checkpoint(seed,u)

def load_actor(seed,arm,u):
    assert arm=="grounded"
    return grounded.load(seed,u)

@functools.lru_cache(maxsize=2)
def behavior(seed,arm,u):
    return load_actor(seed,arm,u).requires_grad_(False)

def setup(seed,u,k,ep):
    # Use separate roll-in seeds from the expensive searched-policy PPO arm.
    own,foe,side,op,sim=large.fixture(seed,u,k,ep)
    return own,foe,side,op,sim+13000000

def run(task,training):
    bindings={"load":load_actor,"checkpoint":checkpoint,"behavior":behavior,
              "rollout_path":path,"frame":grounded.frame,"probabilities":grounded.probabilities,
              "setup":setup,"OUT":data.OUT}
    with ExitStack() as stack:
        for name,val in bindings.items():stack.enter_context(patch.object(ppo,name,val))
        if training:
            seed,_,update=task
            if update==0:
                # The warm-start checkpoint has no on-policy optimizer state. PPO initializes its own.
                assert checkpoint(seed,"grounded",0).is_file()
            ppo.fit(task)
        else:ppo.collect(task)

def collect(task):run(task,False)
def fit(task):run(task,True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=20)
    ap.add_argument("--steps",type=int,choices=(4096,16384),default=4096)
    args=ap.parse_args();ppo.init()
    assert (data.RUN/"warmstart.status").read_text().strip()=="0"
    league.write_locked(data.OUT/"ppo-inputs.json",dict(source=league.v1.filehash(league.ROOT/"scripts/train_mb_grounded_joint.py"),
        warmstart={s:league.v1.filehash(grounded.checkpoint(s,0)) for s in grounded.parent.SEEDS},
        teams=league.v1.filehash(large.OUT/"teams.json"),terminal_reward=True))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=ppo.init) as pool:
        for u in range(args.steps//ppo.BLOCK):
            seeds=[s for s in grounded.parent.SEEDS if not checkpoint(s,"grounded",u+1).exists()]
            todo=[(s,"grounded",u,k) for k in range(ppo.SHARDS) for s in seeds if not path(s,"grounded",u,k).exists()]
            todo.sort(key=lambda t:(-((u+t[3])%5),t[3],t[0]))
            list(pool.map(collect,todo))
            list(pool.map(fit,[(s,"grounded",u) for s in seeds]))
            print("all seeds",(u+1)*ppo.BLOCK,flush=True)

if __name__=="__main__":main()

