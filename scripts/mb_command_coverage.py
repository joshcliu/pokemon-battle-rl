"""Collect nested supervised policy-improvement banks on new training-only roster pairings."""
import argparse
import gzip
import json
import multiprocessing
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mb_paired_improvement_bank as original

NAME="sketch5-mb-command-coverage"
RUN=original.league.ROOT/"runs"/NAME
OUT=original.league.ROOT/"results"/NAME
SMALL=[11,11,11,31,32]
LARGE=[33,33,33,94,95]
SMALL_HIGH=[3,3,3,7,8]
LARGE_HIGH=[8,8,8,24,24]
VAL=[4,4,4,15,13]


def select():
    old=json.loads((original.OUT/"data.json").read_text())["fixtures"]+json.loads((original.audit.OUT/"transfer.json").read_text())["records"]
    used={tuple(sorted((r["own"],r["foe"]))) for r in old}
    groups=defaultdict(list);valid=defaultdict(list)
    rng=np.random.default_rng(961288)
    for i in rng.permutation(original.data.GAMES).tolist():
        g=original.audit.read(i)
        key=tuple(sorted((g["own"],g["foe"])))
        if key in used:continue
        roots=[(j,r) for j,r in enumerate(g["rows"]) if r["turn"]>=2 and len(r["actions"])==4 and np.isfinite(r["outcomes"][:,:,0]).all()]
        if not roots:continue
        if g["validation"]:
            valid[g["op"]].append((key,[i,roots[0][0]]))
            continue
        used.add(key)
        def repeated(root):
            a,b=np.split(root["outcomes"][:,:,0],2)
            return bool(((a.mean(0)>a[:,0].mean())&(b.mean(0)>b[:,0].mean())).any())
        improved=[j for j,r in roots if repeated(r)]
        groups[g["op"],bool(improved)].append([i,improved[0] if improved else roots[0][0]])
    small=[];large=[];validation=[]
    for n,op in enumerate(original.league.OPPONENTS):
        for hi,ns,nl in ((True,SMALL_HIGH[n],LARGE_HIGH[n]),(False,SMALL[n]-SMALL_HIGH[n],LARGE[n]-LARGE_HIGH[n])):
            pool=groups[op,hi]
            assert len(pool)>=nl,(op,hi,len(pool),nl)
            small+=pool[:ns];large+=pool[:nl]
    # A reciprocal roster pair may occur against several archived opponents.
    # Allocate the validation quotas jointly so an early draw cannot strand another stratum.
    pairs=sorted({key for group in valid.values() for key,_ in group})
    slots=[op for op,n in zip(original.league.OPPONENTS,VAL,strict=True) for _ in range(n)]
    lookup={op:dict(items) for op,items in valid.items()}
    options=[[pairs[i] for i in rng.permutation(len(pairs)) if pairs[i] in lookup[op]] for op in slots]
    assigned={}
    def assign(slot,seen):
        for pair in options[slot]:
            if pair in seen:continue
            seen.add(pair)
            previous=assigned.get(pair)
            if previous is None or assign(previous,seen):
                assigned[pair]=slot
                return True
        return False
    for slot in sorted(range(len(slots)),key=lambda n:len(options[n])):
        assert assign(slot,set()),f"Unable to allocate a distinct matchup for {slots[slot]}"
    validation=[lookup[slots[k]][pair] for pair,k in sorted(assigned.items(),key=lambda item:item[1])]
    assert (len(small),len(large),len(validation))==(96,288,40)
    return dict(small=small,large=large,validation=validation)


def collect(spec):
    with patch.object(original,"RUN",RUN):original.collect(spec)


def read(spec):
    with patch.object(original,"RUN",RUN):
        with gzip.open(original.frame_path(*spec),"rb") as f:return pickle.load(f)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=24)
    args=ap.parse_args();original.init()
    with patch.object(original.audit,"RUN",RUN):bridge=original.audit.write_bridge()
    sets=select()
    hashes={str(p.relative_to(original.league.ROOT)):original.league.v1.filehash(p) for p in (
        Path(__file__),OUT/"protocol.md",bridge,original.OUT/"verified.json",original.audit.OUT/"transfer.json",original.league.ROOT/"scripts/mb_paired_improvement_bank.py")}
    original.league.write_locked(OUT/"inputs.json",dict(**sets,hashes=hashes))
    tasks=sets["large"]+sets["validation"]
    rng=np.random.default_rng(61135)
    order=[tasks[n] for n in rng.permutation(len(tasks))]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=original.init) as workers:
        for n,_ in enumerate(workers.map(collect,order),1):
            if n%20==0 or n==len(tasks):print(n,"/",len(tasks),flush=True)
    small={tuple(t) for t in sets["small"]};matrix=[]
    teams={False:set(),True:set()};matchups=set()
    for spec in tasks:
        r=read(spec);pair=tuple(sorted((r["own"],r["foe"])))
        assert pair not in matchups
        matchups.add(pair);teams[r["validation"]].update(pair)
        matrix.append({k:r[k] for k in ("sim","seed","op","own","foe","validation")}|dict(spec=spec,small=tuple(spec) in small))
    assert not teams[True].intersection(teams[False])
    original.league.v1.save(OUT/"data.json",dict(full_terminal_games=16*len(tasks),matrix=matrix,
        distinct_fit_rosters=len(teams[False]),distinct_validation_rosters=len(teams[True])))
    print("Verified",len(tasks),"positions",len(tasks)*16,"terminal games",flush=True)


if __name__=="__main__":main()

