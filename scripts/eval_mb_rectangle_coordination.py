"""Replicate partner-dependent preferences on positions excluded from training."""
import argparse
import functools
import gzip
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
import mb_pair_outcome_data as source
import mb_rectangle_ppo as training
import probe_mb_pair_interactions as probe
from mb_pair_policy import TEMPERATURE
from mb_rollout_branches import restore_root
from train_mb_pair_ppo import init
from vgc_posttrain import Match,batch_obs

DRAWS=8
INDICES=range(source.TRAIN,source.TRAIN+probe.COUNT)

def path(index):
    return training.RUN/"repeated-probes"/f"{index}.pkl.gz"

@torch.no_grad()
def repeat(index):
    dest=path(index)
    if dest.exists():return
    with gzip.open(probe.path(index),"rb") as handle: old=pickle.load(handle)
    row=source.read(index)
    if "ids" in old:
        seed=row["seed"]
        own,foe,seat=probe.pairing(seed,230000+index)
        if (index//20)%2:own,foe=foe,own
        match=Match()
        league.league_opponent(match,row["opponent"],own,foe)
        model=ei.policy(seed,2)
        results=[]
        setup=(own,foe,row["sim"],seat)
        for choice in old["ids"]:
            scores=[]
            for n in range(DRAWS):
                restore_root(match,setup,row["prefix"],row["raw"])
                # Disjoint continuation policy draws; world and simulator RNG start at the same real root.
                draw=100+n
                rng=torch.Generator().manual_seed(row["sim"]+13000+draw*97000)
                match.opponent.generator.manual_seed(row["sim"]+43000+draw*97000)
                done,r=match.step(row["pairs"][choice].tolist())
                while not done:
                    pairs,lp=ei.prior_scores(model,batch_obs(match.obs()),match.view,seed)
                    j=torch.multinomial(torch.from_numpy(lp/TEMPERATURE).softmax(0),1,generator=rng).item()
                    done,r=match.step(pairs[j].tolist())
                scores.append(r)
            results.append(scores)
        record=dict(index=index,ids=old["ids"],previous=old["outcomes"],outcomes=results)
    else:record=dict(index=index)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb") as handle:pickle.dump(record,handle,protocol=5)
    tmp.replace(dest)

def effects(outcomes):
    value=np.asarray(outcomes).mean(1)
    return np.sign(value[::2]-value[1::2]).astype(int)

@functools.lru_cache(maxsize=12)
def trained(seed,arm,update):
    return training.actor(seed,arm,update).eval().requires_grad_(False)

@torch.no_grad()
def report(update):
    rows=[]
    for i in INDICES:
        with gzip.open(path(i),"rb") as f:rep=pickle.load(f)
        if "ids" not in rep:continue
        row=source.read(i)
        old=effects(rep["previous"]);new=effects(rep["outcomes"])
        sides=[int(x) for x in new]
        oldflip=bool(old.prod()<0);flip=bool(new.prod()<0)
        item=dict(index=i,own=row["own"],foe=row["foe"],seat=row["seat"],seed=row["seed"],
                  opponent=row["opponent"],old_flip=oldflip,repeat_flip=flip,same_flip=bool(oldflip and np.array_equal(old,new)),
                  old_outcomes=rep["previous"],new_outcomes=rep["outcomes"],predictions={})
        for arm in ("parent",*training.ARMS):
            model=trained(row["seed"],arm,0 if arm=="parent" else update)
            frame=training.trainer.frame(row,row["seed"])
            dist,_,_=training.policies.probabilities(model,[frame],temperature=1.)
            logits=dist.logits[0,rep["ids"]].numpy()
            pref=np.sign(logits[::2]-logits[1::2]).astype(int)
            pick=int(logits.argmax())
            win_scores=(np.mean(rep["outcomes"],axis=1)+1)/2
            item["predictions"][arm]=dict(signs=pref.tolist(),pick=pick,score=float(win_scores[pick]),
                    correct=int(((pref==new)&(new!=0)).sum()),
                    both=bool(0 not in sides and np.array_equal(pref,new)))
        rows.append(item)
    strict=sum(int((effects(r["new_outcomes"])!=0).sum()) for r in rows)
    res=dict(update=update,decisions=update*training.policies.BLOCK,attempted=len(INDICES),eligible=len(rows),
             initial_reversals=sum(r["old_flip"] for r in rows),replicated_same_reversal=sum(r["same_flip"] for r in rows),
             new_reversals=sum(r["repeat_flip"] for r in rows),strict_conditional_comparisons=strict,
             counts={arm:dict(correct_conditional=sum(r["predictions"][arm]["correct"] for r in rows),
                   changed_rectangle_pick=sum(r["predictions"][arm]["pick"]!=r["predictions"]["parent"]["pick"] for r in rows),
                   paired_rectangle_score_delta=float(np.mean([r["predictions"][arm]["score"]-r["predictions"]["parent"]["score"] for r in rows])),
                   correct_on_repeat_reversals=sum(r["predictions"][arm]["both"] for r in rows if r["repeat_flip"]),
                   correct_on_replicated_reversals=sum(r["predictions"][arm]["both"] for r in rows if r["same_flip"]))
                   for arm in ("parent",*training.ARMS)})
    league.v1.save(training.OUT/f"coordination-{update}.json",dict(**res,rows=rows))
    print(res,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=8)
    ap.add_argument("--report-update",type=int)
    args=ap.parse_args()
    init()
    if args.report_update is not None:report(args.report_update)
    else:
        with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
            for i,_ in enumerate(pool.map(repeat,INDICES),1):
                if i%10==0:print(i,"/",len(INDICES),flush=True)

