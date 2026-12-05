"""Check whether the learned interaction transfers to positions the auxiliary loss never saw."""
import argparse
import functools
import gzip
import pickle
import numpy as np
import torch

import mb_rectangle_ppo as training
import mb_rectangle_data as data
import mb_pair_outcome_data as source
import probe_mb_pair_interactions as probe

@functools.lru_cache(maxsize=12)
def actor(seed,arm,update):
    return training.actor(seed,arm,update).eval().requires_grad_(False)

@torch.no_grad()
def evaluate(rows,update):
    result={}
    for arm in ("two","four"):
        stats=[]
        for row,ids,outs in rows:
            seed=row["seed"];m=actor(seed,arm,update)
            f=training.trainer.frame(row,seed)
            dist,_,orders=training.joint(m.backbone,[f[:3]],1.)
            base=dist.logits[0,ids].numpy()
            coupled=m.pair(dist.probs,orders,torch.from_numpy(f[3][None]).long())[0,ids].numpy()
            measured=np.asarray(outs).mean(1)/2
            true=(measured[0]-measured[1])-(measured[2]-measured[3])
            effect=coupled[0]-coupled[1]-coupled[2]+coupled[3]
            rank=base+coupled
            magn=abs(effect)
            flip=int(rank.argmax()!=base.argmax())
            observed=float(measured[rank.argmax()]-measured[base.argmax()])
            stats.append([true,effect,magn,flip,observed])
        arr=np.array(stats)
        strict=arr[:,0]!=0
        x=arr[strict]
        result[arm]=dict(roots=len(arr),nonzero_interaction=int(strict.sum()),
             head_sign_matches=int((np.sign(x[:,1])==np.sign(x[:,0])).sum()),
             median_abs_interaction=float(np.median(arr[:,2])),
             head_changes_rectangle_pick=int(arr[:,3].sum()),score_change_among_four=float(arr[:,4].mean()))
    return result

def rows(fresh):
    if not fresh:
        return [(r,r["rectangle"]["ids"],[v[:2] for v in r["rectangle"]["outcomes"]]) for r in data.bank()]
    records=[]
    for i in range(source.TRAIN,source.TRAIN+probe.COUNT):
        with gzip.open(probe.path(i),"rb") as f:r=pickle.load(f)
        if "ids" in r:records.append((source.read(i),r["ids"],r["outcomes"]))
    return records

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--update",type=int,required=True)
    args=ap.parse_args();training.rollout.init()
    scores={s:evaluate(rows(s=="heldback"),args.update) for s in ("training","heldback")}
    training.league.v1.save(data.OUT/f"head-credit-{args.update}.json",scores)
    print(scores,flush=True)

