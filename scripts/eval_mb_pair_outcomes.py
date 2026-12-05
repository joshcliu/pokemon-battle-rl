"""Paired league comparisons and held-back tactical diagnostics for joint PPO."""
import argparse
import functools
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_pair_ppo as archived
import mb_benchmark_league as league
import mb_pair_policy as original
import tactical_mb_pair_ppo as probe
from compare_mb_benchmark_league import compare
from mb_pair_outcome_data import OUT, TOTAL, TRAIN, read
from report_mb_benchmark_league import score
from train_mb_pair_outcomes import ARMS, UPDATES, checkpoint, load_actor
from train_mb_pair_ppo import init
from vgc_posttrain import batch_obs

SEEDS=original.SEEDS
MODES=("actor","heuristic")

@functools.lru_cache(maxsize=8)
def trained(seed,arm,u):
    return load_actor(seed,arm,u).requires_grad_(False)

def play(job):
    with patch.object(archived,"actor",trained):
        archived.play(job)

def label(arm,mode):
    return f"pairoutcomes-16k-{arm}-{mode}"

@functools.lru_cache(maxsize=16)
def diagnostic_actor(seed,arm):
    if arm=="parent":
        return original.Actor(seed,"control").requires_grad_(False)
    if arm=="old":
        return original.load(seed,"pair",UPDATES).requires_grad_(False)
    return trained(seed,arm,UPDATES)

@torch.no_grad()
def diagnostic(rows):
    detailed=[]
    for row in rows:
        if "choices" not in row:
            continue
        seed=row["seed"]
        bias=row["biases"][seed] if "biases" in row else row["bias"]
        result={k:row[k] for k in ("index","own","foe","sim","seed","kind","choices")}
        first,second=row["choices"]
        outcomes=np.asarray(row.get("outcomes",row.get("terminal")))
        returns=outcomes.mean(1)
        winner=0 if returns[0]>returns[1] else 1 if returns[1]>returns[0] else None
        result.update(outcomes=outcomes.tolist(),winner=winner,arms={})
        for arm in ("parent","old",*ARMS):
            model=diagnostic_actor(seed,arm)
            pairs,lp=original.ARCHIVED_DISTRIBUTION(model.backbone,batch_obs(row["raw"]))
            assert np.array_equal(pairs.numpy(),row["pairs"])
            scores=lp.numpy()+bias
            base_top=probe.shortlist(row["pairs"],lp.numpy(),bias,row["power"])
            logits=lp
            if model.pair is not None:
                prior=(lp+torch.as_tensor(bias,dtype=lp.dtype)).softmax(0)[None]
                sem=torch.from_numpy(row["semantic"]).long()[None]
                logits=lp+model.pair(prior,pairs[None],sem)[0]
            ranking=logits.numpy()+bias
            top=probe.shortlist(row["pairs"],logits.numpy(),bias,row["power"])
            empirical_pick=int(ranking[second]>ranking[first])
            result["arms"][arm]=dict(preferred=empirical_pick,
                   top8=[v in top for v in (first,second)],greedy=[v==top[0] for v in (first,second)],
                   head_greedy=top[0]!=base_top[0],head_shortlist=set(top)!=set(base_top),
                   head_preference=empirical_pick!=int(scores[second]>scores[first]),
                   base_margin=float(scores[first]-scores[second]),
                   advantage=float(ranking[first]-ranking[second]))
        detailed.append(result)
    strict=[r for r in detailed if r["winner"] is not None]
    summary={}
    for arm in ("parent","old",*ARMS):
        def hits(key):
            return sum(r["arms"][arm][key][r["winner"]] for r in strict)
        other=[r for r in strict if r["winner"]==1]
        shifts=[abs(r["arms"][arm]["advantage"]-r["arms"][arm]["base_margin"]) for r in detailed]
        summary[arm]=dict(correct=sum(r["arms"][arm]["preferred"]==r["winner"] for r in strict),
                          alternative_correct=sum(r["arms"][arm]["preferred"]==1 for r in other),
                          median_abs_margin_change=float(np.median(shifts)),
                          top8=hits("top8"),greedy=hits("greedy"),
                          head_greedy=sum(r["arms"][arm]["head_greedy"] for r in detailed),
                          head_shortlist=sum(r["arms"][arm]["head_shortlist"] for r in detailed),
                          head_preference=sum(r["arms"][arm]["head_preference"] for r in detailed))
    return dict(attempts=len(rows),eligible=len(detailed),strict=len(strict),
                alternative_better=sum(r["winner"]==1 for r in strict),summary=summary,rows=detailed)

def diagnostics():
    import gzip
    import pickle
    old=[]
    for i in range(probe.N_ROOTS):
        with gzip.open(probe.root_path(i),"rb") as f:old.append(pickle.load(f))
    splits={"fresh": [read(i) for i in range(TRAIN,TOTAL)],"previous_probe":old,
            "training": [read(i) for i in range(TRAIN)]}
    for name,rows in splits.items():
        result=diagnostic(rows)
        league.v1.save(OUT/f"diagnostic-{name}.json",result)
        print(name,result["eligible"],result["strict"],result["summary"],flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=50)
    ap.add_argument("--diagnostics",action="store_true")
    args=ap.parse_args()
    init()
    if args.diagnostics:
        diagnostics()
        return
    jobs=[]
    for arm in ARMS:
        for mode in MODES:
            path=str(checkpoint("{seed}",arm,UPDATES))
            _,tasks=league.prepare(SimpleNamespace(mode=mode,label=label(arm,mode),checkpoint=path,seeds=SEEDS,panel="screen"))
            jobs.extend((task,arm,UPDATES) for task in tasks)
    jobs.sort(key=lambda job:(-league.OPPONENTS.index(job[0][6]),job[0][4],job[0][1]))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for i,_ in enumerate(pool.map(play,jobs),1):
            if i%128==0:print(i,"/",len(jobs),flush=True)
    seeds=list(SEEDS)
    scores={};comparisons={}
    for mode in MODES:
        parent="round2-"+mode
        old="pairppo-16384-pair-"+mode
        for candidate in (parent,old,label("rate",mode),label("paired",mode)):
            scores[candidate]=score(candidate,"screen",seeds)
        for left,right in [(parent,label("rate",mode)),(parent,label("paired",mode)),
                           (old,label("rate",mode)),(old,label("paired",mode)),
                           (label("rate",mode),label("paired",mode))]:
            comparisons[f"{left}--{right}"]=compare(left,right,"screen",seeds)
    league.v1.save(OUT/"screen.json",dict(scores=scores,comparisons=comparisons))

if __name__=="__main__":main()

