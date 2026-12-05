"""Measure whether the focal command preference reverses with its partner's command."""
import argparse
import gzip
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
from eval_mb_pair_outcomes import diagnostic_actor
from mb_pair_outcome_data import DRAWS, OUT, RUN, TRAIN, read
from mb_pair_policy import TEMPERATURE, adjusted
from mb_rollout_branches import pairing,restore_root
from train_mb_pair_ppo import init
from vgc_posttrain import Match,batch_obs

COUNT=60

def path(i):
    return RUN/"interactions"/f"{i}.pkl.gz"

@torch.no_grad()
def measure(i):
    dest=path(i)
    if dest.exists():return
    r=read(i)
    result={"index":i}
    if "choices" in r:
        seed=r["seed"]
        own,foe,side=pairing(seed,230000+i)
        if (i//20)%2:own,foe=foe,own
        setup=(own,foe,r["sim"],side)
        match=Match()
        league.league_opponent(match,r["opponent"],own,foe)
        restore_root(match,setup,r["prefix"],r["raw"])
        model=ei.policy(seed,2)
        pairs,scores=ei.prior_scores(model,batch_obs(match.obs()),match.view,seed)
        acts=pairs.numpy()
        assert np.array_equal(acts,r["pairs"])
        first,second=r["choices"]
        focal=r["slot"]; partner=1-focal
        lookup={tuple(a):j for j,a in enumerate(acts)}
        options=[]
        for j in np.where(acts[:,focal]==acts[first,focal])[0]:
            if acts[j,partner]==acts[first,partner]:continue
            other=acts[second].copy()
            other[partner]=acts[j,partner]
            k=lookup.get(tuple(other))
            if k is not None:options.append((min(scores[j],scores[k]),int(j),k))
        if options:
            _,third,fourth=max(options)
            ids=[first,second,third,fourth]
            def terminal(choice,draw):
                restore_root(match,setup,r["prefix"],r["raw"])
                sim=r["sim"]
                rng=torch.Generator().manual_seed(sim+13000+draw*97000)
                match.opponent.generator.manual_seed(sim+43000+draw*97000)
                done,reward=match.step(acts[choice].tolist())
                while not done:
                    ps,sc=ei.prior_scores(model,batch_obs(match.obs()),match.view,seed)
                    j=torch.multinomial(torch.from_numpy(sc/TEMPERATURE).softmax(0),1,generator=rng).item()
                    done,reward=match.step(ps[j].tolist())
                return reward
            assert terminal(first,0)==r["outcomes"][0][0]
            result.update(seed=seed,ids=ids,actions=acts[ids].tolist(),
                          outcomes=r["outcomes"]+[[terminal(j,d) for d in range(DRAWS)] for j in (third,fourth)])
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb") as f:pickle.dump(result,f,protocol=5)
    tmp.replace(dest)

@torch.no_grad()
def report():
    detailed=[]
    arms=("parent","old","rate","paired")
    for i in range(TRAIN,TRAIN+COUNT):
        with gzip.open(path(i),"rb") as f:data=pickle.load(f)
        if "ids" not in data:continue
        r=read(i)
        seed=r["seed"]
        means=(np.mean(data["outcomes"],axis=1)+1)/2
        gaps=np.array([means[0]-means[1],means[2]-means[3]])
        measured=int(np.sign(gaps[0]-gaps[1]))
        strict=bool(np.all(gaps!=0))
        crossover=bool(strict and gaps[0]*gaps[1]<0)
        data.update(terminal_gaps=gaps.tolist(),both_strict=strict,crossover=crossover,interaction_sign=measured,arms={})
        for arm in arms:
            model=diagnostic_actor(seed,arm)
            ps,lp=ei.distribution(model.backbone,batch_obs(r["raw"]))
            assert np.array_equal(ps.numpy(),r["pairs"])
            bias=torch.as_tensor(r["biases"][seed],dtype=lp.dtype)
            if model.pair is not None:
                prior=(lp+bias).softmax(0)[None]
                sem=torch.from_numpy(r["semantic"]).long()[None]
                lp=lp+model.pair(prior,ps[None],sem)[0]
            v=(lp+bias)[data["ids"]].numpy()
            pred=np.array([v[0]-v[1],v[2]-v[3]])
            data["arms"][arm]=dict(both_correct=bool(np.all(np.sign(gaps)==np.sign(pred))),
                 interaction_correct=bool(np.sign(pred[0]-pred[1])==measured),gaps=pred.tolist())
        detailed.append(data)
    strict=[r for r in detailed if r["both_strict"]]
    cross=[r for r in detailed if r["crossover"]]
    nonzero=[r for r in detailed if r["interaction_sign"]]
    scores={arm:dict(both_strict_correct=sum(r["arms"][arm]["both_correct"] for r in strict),
                     crossover_correct=sum(r["arms"][arm]["both_correct"] for r in cross),
                     interaction_correct=sum(r["arms"][arm]["interaction_correct"] for r in nonzero)) for arm in arms}
    summary=dict(attempts=COUNT,eligible=len(detailed),both_strict=len(strict),crossover=len(cross),
                 interaction_nonzero=len(nonzero),scores=scores)
    league.v1.save(OUT/"interactions.json",dict(**summary,rows=detailed))
    print(summary,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--report",action="store_true")
    ap.add_argument("--jobs",type=int,default=14)
    args=ap.parse_args()
    init()
    if args.report:report()
    else:
        league.write_locked(OUT/"interaction-inputs.json",dict(protocol=league.v1.filehash(OUT/"interaction-probe.md"),
                source=league.v1.filehash(league.ROOT/"scripts/probe_mb_pair_interactions.py")))
        with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
            for i,_ in enumerate(pool.map(measure,range(TRAIN,TRAIN+COUNT)),1):
                if i%15==0:print(i,"/",COUNT,flush=True)

