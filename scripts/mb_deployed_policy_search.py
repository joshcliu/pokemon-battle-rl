"""Cross-entropy policy search using terminal returns from the deployed three-turn planner."""
import argparse
import functools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
from mb_pair_policy import ARCHIVED_DISTRIBUTION, SEEDS
from mb_rollout_branches import pairing
from train_mb_pair_ppo import init,train_roster
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-deployed-policy-search"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
DIM=8
POP=10
ROUNDS=4
GAMES=36
FEATURES=["log_prior_temperature","late_log_prior_temperature","mechanics","damage_ko","support",
          "switch","protect","early_speed_control"]
# Scaled policy parameters allow the search to explore different prior entropies and tactical preferences.
SCALE=np.array([1.15,.65,1.05,3.,2.5,2.,2.5,4.])

def policy(seed,own,foe,mode,params):
    w=np.asarray(params)*SCALE
    parent=ei.policy(seed,2)
    original=league.battle_policy
    # Keep the archived search and standalone actor adapters exactly.
    choose=ORIGINAL(mode,seed,own,foe,"candidate")
    def act(match,view,obs):
        def distribution(model,raw):
            pairs,logp=ARCHIVED_DISTRIBUTION(model,raw)
            phi=ei.mechanics(view,pairs)
            late=np.clip((view.turn-2)/6,0,1)
            temp=np.exp(np.clip(w[0]+late*w[1],-3,1.7))
            physical=phi@ei.fitted(seed)
            support=phi[:,10]+phi[:,11]+phi[:,12]+phi[:,13]
            delta=w[2]*physical+w[3]*(phi[:,0]+.8*phi[:,1]-.7*phi[:,4])+w[4]*support
            delta+=w[5]*(phi[:,8]-.4*phi[:,9])+w[6]*(phi[:,6]-.8*phi[:,7])+w[7]*(1-late)*phi[:,10]
            logits=logp*temp+torch.as_tensor(delta,dtype=logp.dtype)
            return pairs,logits.log_softmax(0)
        with patch.object(ei,"distribution",distribution):
            return choose(match,view,obs)
    return act

ORIGINAL=league.battle_policy

def train_fixture(stage,i):
    idx=(stage+1)*GAMES+i
    seed=SEEDS[(i+stage)%4]
    a,b,seat=pairing(seed,850000+idx)
    if (i//4+stage)%2:a,b=b,a
    # One encounter with each lighter opponent and three with each champion per block of nine.
    field=(*league.OPPONENTS[:3],*([league.OPPONENTS[3]]*3),*([league.OPPONENTS[4]]*3))
    return seed,train_roster(a),train_roster(b),seat,field[(i+stage)%9],1_690_000_000+idx

def game_path(stage,candidate,i):
    return RUN/"fitness"/f"{stage}-{candidate}-{i}.json"

@torch.no_grad()
def play(task):
    stage,candidate,i,w=task
    dest=game_path(stage,candidate,i)
    if dest.exists():return
    seed,own,foe,seat,op,sim=train_fixture(stage,i)
    act=policy(seed,own,foe,"heuristic",w)
    match=Match()
    league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    while True:
        done,reward=match.step(act(match,match.view,batch_obs(match.obs())))
        if done:break
    league.v1.save(dest,dict(seed=seed,own=Path(own).stem,foe=Path(foe).stem,seat=seat,opponent=op,sim=sim,
        lineup=match.lineup,opp_lineup=match.opponent.lineup,reward=reward))

def fitness(stage,k,mix):
    records=[json.loads(game_path(stage,k,i).read_text()) for i in range(GAMES)]
    return sum(mix[op]*np.mean([(r["reward"]+1)/2 for r in records if r["opponent"]==op]) for op in mix)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=28)
    args=ap.parse_args()
    init()
    mix=json.loads((league.OUT/"weights.json").read_text())["weights"]
    league.write_locked(OUT/"inputs.json",dict(source=league.v1.filehash(Path(__file__)),league=league.v1.filehash(league.OUT/"protocol.json"),
            weights=mix,features=FEATURES,rounds=ROUNDS,population=POP,games_per_candidate=GAMES))
    mean=np.zeros(DIM);std=np.ones(DIM)
    finalists=[]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for stage in range(ROUNDS+1):
            if stage<ROUNDS:
                rng=np.random.default_rng([7920,671,stage])
                eps=rng.normal(size=((POP-2)//2,DIM))
                pop=np.vstack([np.zeros(DIM),mean,mean+std*eps,mean-std*eps]).clip(-3,3)
            else:
                pop=np.vstack([np.zeros(DIM),mean,*finalists])
            league.write_locked(OUT/f"population-{stage}.json",pop.tolist())
            jobs=[(stage,k,i,w) for i in range(GAMES) for k,w in enumerate(pop) if not game_path(stage,k,i).exists()]
            list(pool.map(play,jobs))
            scores=np.array([fitness(stage,k,mix) for k in range(len(pop))])
            elite=np.argsort(-scores,kind="stable")[:3]
            league.v1.save(OUT/f"fitness-{stage}.json",dict(scores=scores.tolist(),elite=elite.tolist()))
            if stage==ROUNDS:
                best=int(scores.argmax())
                league.write_locked(OUT/"policy.json",dict(weights=pop[best].tolist(),validation=scores.tolist(),
                          chosen=best,initialization="round2",training_seeds=SEEDS))
            else:
                finalists.append(pop[elite[0]])
                mean=.30*mean+.70*pop[elite].mean(0)
                std=np.maximum(.28,.40*std+.60*pop[elite].std(0))
            print("phase",stage,"range",scores.min(),scores.max(),"parent",scores[0],flush=True)

if __name__=="__main__":main()

