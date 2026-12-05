"""Build equal-budget action feedback under two continuation policies on disjoint training splits."""
import argparse
import gzip
import json
import multiprocessing
import os
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import torch

import mb_context_credit_data as data
import mb_expert_iteration as expert
import measure_mb_continuation_credit as audit
from train_mb_pair_ppo import init
from vgc_posttrain import Match, batch_obs

league = audit.league
NAME = "sketch5-mb-paired-improvement"
RUN = league.ROOT / "runs" / NAME
OUT = league.ROOT / "results" / NAME
LIMITS = ([10,10,10,33,33],[5,5,5,16,17])
DRAWS = 4


def cases():
    excluded = {i for i, _ in json.loads((audit.OUT / "inputs.json").read_text())["cases"]}
    caps = {(bool(v),op):n for v,row in enumerate(LIMITS) for op,n in zip(league.OPPONENTS,row,strict=True)}
    count = Counter()
    selected = []
    for i in range(data.GAMES):
        if i in excluded:
            continue
        g = audit.read(i)
        key = g["validation"],g["op"]
        if count[key] >= caps[key]:
            continue
        for j,root in enumerate(g["rows"]):
            if root["turn"]>=2 and len(root["actions"])==4 and np.isfinite(root["outcomes"][:,:,0]).all():
                count[key]+=1
                selected.append([i,j])
                break
        if count==caps:
            return selected
    raise ValueError(f"Insufficient available cases {count}")


def frame_path(i,j):
    return RUN / "frames" / f"{i}-{j}.pkl.gz"


@torch.no_grad()
def collect(spec):
    i,j=spec
    with patch.object(audit,"RUN",RUN),patch.object(audit,"DRAWS",DRAWS):
        audit.measure(spec)
    dest=frame_path(i,j)
    if dest.exists():
        return
    g=audit.read(i)
    root=g["rows"][j]
    own,foe,seat,op,seed,sim,valid=data.fixture(i)
    m=Match()
    league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native")
    generator=torch.Generator().manual_seed(sim+1020)
    model=expert.policy(seed,2)
    for _ in range(root["request"]):
        pairs,scores=expert.prior_scores(model,batch_obs(m.obs()),m.view,seed)
        a=torch.multinomial(torch.from_numpy(scores/1.5).softmax(0),1,generator=generator)
        assert not m.step(pairs[int(a)].tolist())[0]
    raw=m.obs()
    np.testing.assert_array_equal(raw["observation"],root["obs"])
    pairs,_=expert.distribution(model,batch_obs(raw))
    phi=expert.mechanics(m.view,pairs).astype(np.float32)
    lookup={tuple(p):n for n,p in enumerate(pairs.tolist())}
    chosen=np.array([lookup[tuple(p)] for p in root["actions"]])
    assert len(set(chosen))==4
    np.testing.assert_allclose(phi[chosen],root["mechanics"],atol=1e-5,rtol=1e-5)
    result=json.loads((RUN/"branches"/f"{i}-{j}.json").read_text())
    full=np.array(result["deployed"],dtype=np.float32)
    cheap=np.array(result["cheap"],dtype=np.float32)[:DRAWS]
    assert cheap.shape==full.shape==(DRAWS,4) and np.isfinite(cheap).all() and np.isfinite(full).all()
    value=dict(raw=raw,pairs=pairs.numpy().astype(np.int16),phi=phi,chosen=chosen,cheap=cheap.mean(0),
        deployed=full.mean(0),validation=valid,op=op,own=g["own"],foe=g["foe"],seed=seed,sim=sim)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as f:
        pickle.dump(value,f,protocol=5)
    tmp.replace(dest)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=16)
    args=ap.parse_args()
    init()
    with patch.object(audit,"RUN",RUN):
        bridge=audit.write_bridge()
    specs=cases()
    league.write_locked(OUT/"inputs.json",dict(cases=specs,hashes={str(p.relative_to(league.ROOT)):league.v1.filehash(p)
        for p in (OUT/"protocol.md",league.ROOT/"scripts/mb_paired_improvement_bank.py",league.ROOT/"scripts/measure_mb_continuation_credit.py",
                  audit.OUT/"inputs.json",bridge)}))
    pilot=json.loads((audit.OUT/"transfer.json").read_text())
    advance=pilot["authentic_split"]["mean"]>0
    league.v1.save(OUT/"pilot-decision.json",dict(advance=advance,authentic_split=pilot["authentic_split"]))
    if not advance:
        print("Stopped at the prespecified pilot gate",flush=True)
        return
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as workers:
        for n,_ in enumerate(workers.map(collect,specs),1):
            if n%12==0:print(n,"/",len(specs),flush=True)
    groups={False:set(),True:set()}
    matrix=[]
    for i,j in specs:
        with gzip.open(frame_path(i,j),"rb") as f:r=pickle.load(f)
        groups[r["validation"]].update([r["own"],r["foe"]])
        matrix.append({k:r[k] for k in ("own","foe","validation","op","seed","sim")}|dict(index=i,root=j))
    assert not groups[False].intersection(groups[True])
    league.v1.save(OUT/"data.json",dict(fixtures=matrix,terminal_games_per_teacher=len(specs)*4*DRAWS,
                 fit_rosters=len(groups[False]),validation_rosters=len(groups[True])))


if __name__=="__main__":
    main()

