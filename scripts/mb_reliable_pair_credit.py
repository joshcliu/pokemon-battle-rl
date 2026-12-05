"""Estimate the repeatability of action interactions with fresh simulator and continuation draws."""
import argparse
import functools
import gzip
import multiprocessing
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import mb_benchmark_league as league
import mb_training_returns as branches
from train_mb_pair_ppo import init

NAME="sketch5-mb-repeatable-credit"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
DRAWS=24
GAMES=192
BASE_FIXTURE=branches.fixture
BASE_OPPONENT=league.league_opponent

def path(i):return RUN/"data"/f"{i:04d}.pkl.gz"

def fixture(i):
    own,foe,seat,_,seed,sim,valid=BASE_FIXTURE(8192+i)
    ops=(*league.OPPONENTS[:3],*([league.OPPONENTS[3]]*3),*([league.OPPONENTS[4]]*3))
    return own,foe,seat,ops[(i+i//8)%9],seed,sim,valid

def opponent(match,op,own,foe):
    BASE_OPPONENT(match,op,own,foe)
    if op not in league.OLD:return
    original=match.opponent.order
    last=[None,None]
    def order(view):
        key=(match.seed,match.battle.turn,len(match.battle.input_log))
        if key!=last[0]:
            last[:]=[key,original(view)]
        return last[1]
    match.opponent.order=order

def candidates(pairs,lp,phi,scores,rng):
    order=np.argsort(-scores,kind="stable")
    best=int(order[0]);left,right=pairs[best]
    lookup={tuple(pair):n for n,pair in enumerate(pairs)}
    first=[int(j) for j in order if pairs[j,0]!=left and pairs[j,1]==right][:8]
    second=[int(j) for j in order if pairs[j,1]!=right and pairs[j,0]==left][:8]
    blocks=[]
    for a in first:
        for b in second:
            c=lookup.get((pairs[a,0],pairs[b,1]))
            if c is not None:blocks.append((min(scores[a],scores[b],scores[c]),[best,a,b,int(c)]))
    if not blocks:return [best]
    blocks.sort(key=lambda x:-x[0])
    # Select from the four most plausible legal rectangles; sample before seeing any branch outcome.
    return blocks[int(rng.integers(min(4,len(blocks))))][1]

def collect(i):
    with patch.object(branches,"fixture",fixture),patch.object(branches,"propose",candidates),patch.object(branches,"DRAWS",DRAWS),patch.object(branches,"path",path),patch.object(branches,"RUN",RUN),patch.object(league,"league_opponent",opponent):
        branches.collect(i)

def metrics(rows,draws):
    early=[];late=[];roles=Counter();validates=Counter()
    for record,root in rows:
        y=(root["outcomes"][:,:,0]+1)/2
        valid=np.isfinite(y).all(1)
        if y.shape[1]!=4:continue
        a=y[:draws][valid[:draws]];b=y[12:][valid[12:]]
        if len(a)!=draws or len(b)<8:continue
        def gaps(t):
            z=t.mean(0)
            return np.array([z[0]-z[1],z[2]-z[3]])
        x,z=gaps(a),gaps(b)
        early.append(x);late.append(z)
        roles[record["op"]]+=1
        if x.prod()<0 and z.prod()<0 and np.array_equal(np.sign(x),np.sign(z)):validates[record["op"]]+=1
    x,z=np.stack(early),np.stack(late)
    first=x[:,0]-x[:,1];held=z[:,0]-z[:,1]
    chosen=x.prod(1)<0
    both=chosen&(z.prod(1)<0)&(np.sign(z)==np.sign(x)).all(1)
    strong=chosen&(np.abs(x).min(1)>=.25)
    return dict(roots=len(x),early_reversals=int(chosen.sum()),independent_reversals=int((z.prod(1)<0).sum()),
         same_reversal=int(both.sum()),strong_reversals=int(strong.sum()),strong_repeated=int((strong&both).sum()),
         interaction_correlation=float(np.corrcoef(first,held)[0,1]),by_opponent=dict(roles),repeated_by_opponent=dict(validates))

def report():
    rows=[];fixtures=[];total=invalid=0
    for i in range(GAMES):
        with gzip.open(path(i),"rb") as f:g=pickle.load(f)
        fixtures.append({k:v for k,v in g.items() if k!="rows"})
        for r in g["rows"]:
            y=r["outcomes"][:,:,0];total+=y.size;invalid+=int((~np.isfinite(y)).sum())
            if len(r["actions"])==4:rows.append((g,r))
    splits={n:metrics(rows,n) for n in (2,6,12)}
    result=dict(games=GAMES,roots_with_rectangle=len(rows),complete=total-invalid,unavailable_or_cutoff=invalid,
             splits=splits,fixtures=fixtures)
    league.v1.save(OUT/"signal.json",result);print({n:{k:s[k] for k in ("roots","early_reversals","same_reversal","interaction_correlation")} for n,s in splits.items()},flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=10);args=ap.parse_args();init()
    league.write_locked(OUT/"inputs.json",dict(games=GAMES,draws=DRAWS,source={p:league.v1.filehash(league.ROOT/p) for p in
              ("scripts/mb_reliable_pair_credit.py","scripts/mb_training_returns.py","simulator/training_action_returns.cjs",
               "results/"+NAME+"/protocol.md","results/sketch5-mb-search-policy-ppo/teams.json")}))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(collect,range(GAMES)),1):
            if n%16==0:print(n,"/",GAMES,flush=True)
    report()

