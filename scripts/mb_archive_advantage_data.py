"""Recover complete-episode returns and matched tactical disagreements from existing PPO rollouts."""
import gzip
import hashlib
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import mb_benchmark_league as league
from mb_pair_policy import SEEDS

NAME="sketch5-mb-archive-advantage"
OUT=league.ROOT/"results"/NAME
RUN=league.ROOT/"runs"/NAME
SOURCES=[("sketch5-mb-pair-ppo","control"),("sketch5-mb-pair-ppo","pair"),
         ("sketch5-mb-pair-outcomes","rate"),("sketch5-mb-pair-outcomes","paired")]

def dest(seed,update,k):
    return RUN/"data"/f"{seed}-{update}-{k}.npz"

def collect(task):
    seed,u,k=task
    path=dest(*task)
    if path.exists():return
    records={}
    sources=SOURCES if u else [("sketch5-mb-pair-ppo","shared")]
    groups={}
    for run,arm in sources:
        f=league.ROOT/"runs"/run/"rollouts"/f"{arm}-{seed}"/f"{u}-{k}.pkl.gz"
        with gzip.open(f,"rb") as stream:data=pickle.load(stream)
        for n,ep in enumerate(data["episodes"]):
            if "terminal" not in ep:continue
            sim=ep["sim"]
            end=data["episodes"][n+1]["start"] if n+1<len(data["episodes"]) else len(data["frames"])
            prefix=[]
            for i in range(ep["start"],end):
                raw,pairs,_,_=data["frames"][i]
                digest=hashlib.blake2b(raw["observation"].tobytes()+raw["action_mask"].tobytes(),digest_size=12).digest()
                key=(sim,ep["op"],tuple(prefix),digest)
                if key not in groups:
                    groups[key]=len(records)
                    records[groups[key]]=(raw["observation"],sim,{})
                _,_,actions=records[groups[key]]
                action=tuple(map(int,pairs[data["actions"][i]]))
                stats=actions.setdefault(action,[])
                stats.append((ep["terminal"],float(data["adv"][i]),float(data["old"][i])))
                prefix.append(action)
    arrays={"obs":[],"sim":[],"actions":[],"target":[],"adv":[],"prob":[],"valid":[]}
    for obs,sim,actions in records.values():
        valid=len(actions)
        specs=list(actions)
        stats=np.asarray([np.mean(actions[a],axis=0) for a in specs],dtype=np.float32)
        arrays["obs"].append(obs.astype(np.float16))
        arrays["sim"].append(sim)
        arrays["actions"].append(np.pad(np.array(specs,dtype=np.int16),((0,4-valid),(0,0)),mode="edge"))
        for j,field in enumerate(("target","adv","prob")):
            arrays[field].append(np.pad(stats[:,j],(0,4-valid),mode="edge"))
        arrays["valid"].append(valid)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp.npz")
    if arrays["obs"]:
        pack={k:np.stack(v) for k,v in arrays.items()}
        assert np.isfinite(pack["obs"]).all()
    else:
        pack=dict(obs=np.empty((0,6936),np.float16),sim=np.empty(0,int),actions=np.empty((0,4,2),np.int16),
                  **{key:np.empty((0,4),np.float32) for key in ("target","adv","prob")}, valid=np.empty(0,int))
    np.savez_compressed(tmp,**pack)
    tmp.replace(path)

def main():
    league.write_locked(OUT/"inputs.json",dict(sources=SOURCES,script=league.v1.filehash(Path(__file__)),
        inputs={r:league.v1.filehash(league.ROOT/"results"/r/"inputs.json") for r,_ in SOURCES}))
    jobs=[(s,u,k) for s in SEEDS for u in range(8) for k in range(64)]
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context("spawn")) as pool:
        for i,_ in enumerate(pool.map(collect,jobs),1):
            if i%256==0:print(i,"/",len(jobs),flush=True)
    total=matched=discordant=0
    for job in jobs:
        with np.load(dest(*job)) as data:
            mask=data["valid"]>1;total+=len(mask);matched+=int(mask.sum())
            discordant+=int(((data["target"].max(1)-data["target"].min(1)>0)&mask).sum())
    league.v1.save(OUT/"data.json",dict(positions=total,multiple_choices=matched,different_returns=discordant))
    print(total,matched,discordant,flush=True)

if __name__=="__main__":main()

