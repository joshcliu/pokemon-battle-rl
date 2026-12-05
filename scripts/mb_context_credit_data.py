"""Collect terminal returns for plausible joint commands against all five frozen opponents."""
import argparse
import gzip
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np

import mb_benchmark_league as league
import mb_reliable_pair_credit as pilot
import mb_training_returns as branches
from train_mb_pair_ppo import init

NAME="sketch5-mb-context-credit"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
GAMES=1024
DRAWS=12

def path(i):return RUN/"data"/f"{i:04d}.pkl.gz"

def fixture(i):
    own,foe,seat,_,seed,sim,valid=pilot.BASE_FIXTURE(24000+i)
    field=(*league.OPPONENTS[:3],*([league.OPPONENTS[3]]*3),*([league.OPPONENTS[4]]*3))
    return own,foe,seat,field[i%9],seed,sim,valid

def collect(i):
    with patch.object(branches,"fixture",fixture),patch.object(branches,"propose",pilot.candidates),patch.object(branches,"DRAWS",DRAWS),patch.object(branches,"path",path),patch.object(branches,"RUN",RUN),patch.object(league,"league_opponent",pilot.opponent):
        branches.collect(i)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=16)
    args=ap.parse_args();init()
    league.write_locked(OUT/"inputs.json",dict(games=GAMES,draws=DRAWS,source={p:league.v1.filehash(league.ROOT/p) for p in
        ("scripts/mb_context_credit_data.py","scripts/mb_reliable_pair_credit.py","scripts/mb_training_returns.py",
         "simulator/training_action_returns.cjs","results/"+NAME+"/protocol.md","results/sketch5-mb-search-policy-ppo/teams.json")}))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(collect,range(GAMES)),1):
            if n%64==0:print(n,"/",GAMES,flush=True)
    matrix=[];rect=done=missing=0
    for i in range(GAMES):
        with gzip.open(path(i),"rb") as f:g=pickle.load(f)
        matrix.append({k:v for k,v in g.items() if k!="rows"})
        for r in g["rows"]:
            if len(r["actions"])!=4:continue
            v=r["outcomes"][:,:,0];rect+=1;done+=int(np.isfinite(v).sum());missing+=int((~np.isfinite(v)).sum())
    league.v1.save(OUT/"data.json",dict(rectangles=rect,complete=done,missing=missing,fixtures=matrix))
    print(rect,done,missing,flush=True)

if __name__=="__main__":main()

