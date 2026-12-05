"""Resume missing actor-training shards when a speculative opponent has no legal second slot."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import torch
import mb_natural_actor_ppo as study
import mb_pair_forecast_compat as compat

ACTIVE=None


def init():
    study.init()
    archived=compat.original_forecast
    def forecast(service,pos,orders,beliefs,depth):
        policy=compat.continuation.players()[0].policy
        original=policy.get_dist_from_logits
        def distribution(logits,mask,action=None):
            try:
                return original(logits,mask,action)
            except ValueError as exc:
                if action is None or "Expected parameter logits" not in str(exc) or not torch.isfinite(logits).all():
                    raise
                conditioned=policy._update_mask(mask,action)
                halves=conditioned.reshape(len(conditioned),2,-1)
                if not (halves.eq(1).sum(-1)==0).any():raise
                row=dict(task=ACTIVE,turn=pos.get("turn"),first=action.tolist(),available=halves.eq(1).sum(-1).tolist())
                with (study.RUN/"empty-hypothetical-mask.jsonl").open("a") as stream:
                    stream.write(json.dumps(row)+"\n")
                raise compat.UnknownDummy("no legal second command after a speculative BC first command") from exc
        with patch.object(policy,"get_dist_from_logits",distribution):
            return archived(service,pos,orders,beliefs,depth)
    compat.original_forecast=forecast


def run_one(task):
    global ACTIVE
    ACTIVE=task
    try:
        study.collect(task)
    except Exception as exc:
        with (study.RUN/"recovery-errors.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(task=task,error=repr(exc)[:1200]))+"\n")
        raise


def plan():
    r=study.RUN/"collect0.status"
    if not r.exists():r=study.RUN/"first-collection-attempt"/"collect0.status"
    assert int(r.read_text())!=0
    existing=sorted((study.RUN/"rollouts").glob("*/*.pkl.gz"))
    files=[Path(__file__),study.OUT/"inputs.json",Path(compat.__file__)]
    study.league.write_locked(study.OUT/"training-recovery.json",dict(description=
        "A speculative BC actor sampled a first command with no legal second command. Its finite raw logits cannot define a categorical distribution. Only such internal forecasts use the archived no-world fallback. Every real game still runs to termination on its original scheduled seed.",
        retained={str(f.relative_to(study.RUN)):study.league.v1.filehash(f) for f in existing},
        sources={str(p.relative_to(study.data.ROOT)):study.league.v1.filehash(p) for p in files}))
    print("sealed",len(existing),"completed shards",flush=True)


def verify():
    rec=study.data.read(study.OUT/"training-recovery.json")
    for rel,sha in rec["retained"].items():assert study.league.v1.filehash(study.RUN/rel)==sha
    print("verified",len(rec["retained"]),"initial rollout hashes",flush=True)


def collect(u,jobs):
    pending=study.tasks(u)
    with ProcessPoolExecutor(jobs,mp_context=get_context("spawn"),initializer=init) as pool:
        futures={pool.submit(run_one,t):t for t in pending}
        errors=[]
        for n,f in enumerate(as_completed(futures),1):
            try:f.result()
            except Exception as exc:
                errors.append((futures[f],repr(exc)[:350]))
                print("unresolved",errors[-1],flush=True)
            if n%32==0 or n==len(futures):print(n,"/",len(futures),flush=True)
    if errors:raise RuntimeError(errors[:8])
    assert not study.tasks(u)
    verify()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("plan","smoke","collect","verify"))
    p.add_argument("--update",type=int,default=0);p.add_argument("--jobs",type=int,default=44)
    a=p.parse_args()
    if a.stage=="plan":plan()
    elif a.stage=="smoke":
        init()
        with patch.object(study,"shardfile",lambda *_:study.RUN/"diagnostics"/"recovered-3-0-28.pkl.gz"):
            run_one((3,study.ARMS[0],0,28))
        print("finished failed fixture on original randomness",flush=True)
    elif a.stage=="collect":collect(a.update,a.jobs)
    else:verify()

