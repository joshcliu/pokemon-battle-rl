"""Estimate action-conditional terminal outcomes on tournament teams used only for training."""
import argparse
import atexit
import functools
import gzip
import json
import multiprocessing
import os
import pickle
import selectors
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
import mb_neural_continuations as continuations
from pokemon_rl.battle import node_binary
from pokemon_rl.vgcbench import CACHE
from train_mb_pair_ppo import init
from train_mb_search_policy_ppo import rosters
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-model-returns"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
GAMES=1024
WIDTH=16
DRAWS=3

@functools.lru_cache(maxsize=1)
def server():
    RUN.mkdir(parents=True,exist_ok=True)
    with patch.object(continuations,"RUN",RUN):
        source=continuations.helper()
    proc=subprocess.Popen([node_binary(),str(league.ROOT/"simulator/training_action_returns.cjs"),
        str(CACHE/"showdown"),str(source)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    ready=selectors.DefaultSelector()
    ready.register(proc.stdout,selectors.EVENT_READ)
    def close():
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        ready.close()
    atexit.register(close)
    return proc,ready

def request(packet):
    proc,ready=server()
    proc.stdin.write(json.dumps(packet)+"\n");proc.stdin.flush()
    if not ready.select(120):raise TimeoutError("No terminal branch response in 120s")
    result=json.loads(proc.stdout.readline())
    if "error" in result:raise RuntimeError(result["error"])
    return result["returns"]

def fixture(i):
    rng=np.random.default_rng([318300,i])
    # Hold out entire rosters for supervised validation, including the opposing side.
    teams=sorted(rosters())
    shuffled=np.random.default_rng(20267920).permutation(teams)
    valid=i%8==0
    pool=shuffled[:64] if valid else shuffled[64:]
    a,b=rng.choice(pool,2,replace=False)
    side=("p1","p2")[(i+i//32)%2]
    seed=2+(i+i//8)%4
    return str(a),str(b),side,league.OPPONENTS[(i//2)%3],seed,1595000000+i,valid

def path(i):
    return RUN/"data"/f"{i:04}.pkl.gz"

def propose(pairs,lp,phi,scores,rng):
    ranked=np.argsort(-scores,kind="stable")
    chosen=list(dict.fromkeys([*ranked[:5],lp.argmax(),phi[:,0].argmax()]))
    for slot in (0,1):
        for other in ranked:
            if pairs[other,1-slot]==pairs[ranked[0],1-slot] and pairs[other,slot]!=pairs[ranked[0],slot]:
                if other not in chosen:chosen.append(other)
                break
    perturb=rng.gumbel(size=len(pairs))
    while len(chosen)<min(len(pairs),WIDTH):
        distance=(pairs[:,None]!=pairs[chosen][None]).sum(2).min(1)
        utility=.55*scores+1.5*distance+perturb
        utility[chosen]=-np.inf
        chosen.append(int(utility.argmax()))
    return [int(j) for j in chosen[:WIDTH]]

@torch.no_grad()
def collect(i):
    dest=path(i)
    if dest.exists():return
    own,foe,seat,op,seed,sim,valid=fixture(i)
    match=Match()
    league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    model=ei.policy(seed,2)
    rng=np.random.default_rng([9832,i])
    actor_rng=torch.Generator().manual_seed(sim+1020)
    offsets=(i%3,3+(i//3)%3,6+(i//9)%5)
    rows=[]
    for k in range(12):
        raw=match.obs()
        ps,lp=ei.distribution(model,batch_obs(raw))
        phi=ei.mechanics(match.view,ps)
        pairs=ps.numpy();scores=lp.numpy()+phi@ei.fitted(seed)
        if k in offsets and len(ps)>=2:
            ids=propose(pairs,lp.numpy(),phi,scores,rng)
            orders=[ei.text_choice(match.view,pairs[j].tolist()).removeprefix("/choose ") for j in ids]
            baseline=match.opponent.generator.get_state()
            replies=[]
            for draw in range(DRAWS):
                match.opponent.generator.manual_seed(sim+110030*k+153321*draw)
                replies.append(match.opponent.order(match.battle.players[match.foe]) if match.battle.needs_action(match.foe) else None)
            match.opponent.generator.set_state(baseline)
            active=[m.name if m and not m.fainted else None for m in match.view.active_pokemon]
            outcomes=request(dict(log=match.battle.input_log,turn=match.battle.turn,seat=seat,active=active,
                                  key=f"joint-terminal-{sim}-{k}",replies=replies,orders=orders))
            vals=np.array([[entry if entry is not None else [None]*3 for entry in draw] for draw in outcomes],dtype=np.float32)
            assert vals.shape==(DRAWS,len(ids),3)
            rows.append(dict(request=k,turn=match.battle.turn,obs=raw["observation"].astype(np.float32),
                  actions=pairs[ids].astype(np.int16),mechanics=phi[ids].astype(np.float32),
                  logp=lp.numpy()[ids],outcomes=vals,orders=orders))
        if len(rows)>=len(offsets) or k>=max(offsets):break
        j=torch.multinomial(torch.from_numpy(scores/1.5).softmax(0),1,generator=actor_rng).item()
        done,_=match.step(pairs[j].tolist())
        if done:break
    record=dict(index=i,seed=seed,sim=sim,own=Path(own).stem,foe=Path(foe).stem,op=op,seat=seat,
        lineup=match.lineup,opp_lineup=match.opponent.lineup,validation=valid,rows=rows)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as f:pickle.dump(record,f,protocol=5)
    tmp.replace(dest)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=12);ap.add_argument("--games",type=int,default=GAMES)
    args=ap.parse_args();init()
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(collect,range(args.games)),1):
            if n%32==0 or n==args.games:print(n,"/",args.games,flush=True)
    counts=dict(positions=0,complete=0,invalid_or_cutoff=0)
    matrix=[]
    for i in range(args.games):
        with gzip.open(path(i),"rb") as f:r=pickle.load(f)
        matrix.append({k:v for k,v in r.items() if k!="rows"})
        for root in r["rows"]:
            returns=root["outcomes"][:,:,0]
            counts["positions"]+=1;counts["complete"]+=int(np.isfinite(returns).sum())
            counts["invalid_or_cutoff"]+=int((~np.isfinite(returns)).sum())
    league.v1.save(OUT/f"data-{args.games}.json",dict(**counts,fixtures=matrix))
    print(counts,flush=True)

if __name__=="__main__":main()

