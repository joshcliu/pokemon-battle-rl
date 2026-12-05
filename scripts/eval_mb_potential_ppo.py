"""Paired standalone and mirrored head-to-head tests at each locked decision budget."""
import argparse
import copy
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from mb_joint_mechanics_ppo import joint, options
from mb_policy_iteration_eval import SEEDS
from mb_potential import ARMS, OUT, RUN, STEPS
from mb_potential_ppo import folder, learn_model
from poke_env.environment import DoublesEnv
from vgc_posttrain import Match, atomic_rows

PAIRS = tuple(itertools.combinations(ARMS,2))


def cells():
    lock=json.loads((OUT/"rosters.json").read_text())
    for s in SEEDS:
        for i,a in enumerate(lock["test_a"]):
            for j,b in enumerate(lock["test_b"]):
                yield s,i,j,a,b


@lru_cache(maxsize=12)
def actor(arm,s,k):
    state=torch.load(folder(arm,s)/f"policy-{k}.pt",weights_only=True,map_location="cpu")
    assert (state["steps"],state["arm"],state["seed"])==(k,arm,s)
    m=learn_model(arm,s)
    m.load_state_dict(state["model"])
    return m.requires_grad_(False).eval()


def move(model,raw,view,seed):
    dist,_,pairs=joint(model,[options(model.base,raw,view,seed)],temperature=1.)
    return pairs[0,dist.logits[0].argmax()].tolist()


@torch.no_grad()
def score(task):
    k,(seed,i,j,a,b)=task
    dest=RUN/"scores"/str(k)/f"{seed}-{i}-{j}.csv"
    if dest.exists(): return
    match=Match()
    match.opponent=copy.copy(match.opponent)
    native=match.opponent.order
    models={arm:actor(arm,seed,k) for arm in ARMS}
    def rival(view):
        raw=dict(observation=match.player.embed_battle(view,fake_rating=2000),
                 action_mask=np.asarray(DoublesEnv.get_action_mask(view),dtype=np.int8))
        pair=move(models[other],raw,view,seed)
        return DoublesEnv.action_to_order(np.asarray(pair),view,strict=True).message.removeprefix("/choose ")
    rows=[]
    def play(arm, other_arm, own, foe, sim, side):
        match.reset(own,foe,sim,side,preview="native")
        while True:
            done,r=match.step(move(models[arm],match.obs(),match.view,seed))
            if done: break
        rows.append(dict(steps=k,seed=seed,i=i,j=j,mode=mode,direction=d,rep=rep,sim=sim,side=side,
                         own=Path(own).stem,foe=Path(foe).stem,arm=arm,opponent=other_arm,
                         lineup=match.lineup,opp_lineup=match.opponent.lineup,reward=r))
    mode="bc"
    for d,(own,foe) in enumerate(((a,b),(b,a))):
        for rep in range(4):
            sim=1_100_000_000+seed*100000+i*1000+j*20+d*6+rep
            side=("p1","p2")[rep%2]
            for arm in ARMS: play(arm,"bc",own,foe,sim,side)
            assert len({(r["lineup"],r["opp_lineup"]) for r in rows[-3:]})==1
    mode="direct"
    match.opponent.order=rival
    for rep in range(2):
        sim=1_120_000_000+seed*100000+i*1000+j*20+rep
        for left,right in PAIRS:
            for d,(arm,other) in enumerate(((left,right),(right,left))):
                play(arm,other,a,b,sim,("p1","p2")[rep])
        assert len({(r["lineup"],r["opp_lineup"]) for r in rows[-6:]})==1
    match.opponent.order=native
    atomic_rows(dest,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps",type=int,choices=STEPS)
    p.add_argument("--workers",type=int,default=32)
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for idx,_ in enumerate(pool.map(score,((args.steps,c) for c in cells())),1):
            if idx%32==0: print(args.steps,idx,"/ 256",flush=True)
