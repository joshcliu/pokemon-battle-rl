"""Recover public move effects and refine candidate tactical reversals from actual training boards."""
import argparse
import functools
import gzip
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import mb_benchmark_league as league
import mb_command_coverage as coverage
import mb_context_credit_data as context
import mb_expert_iteration as expert
import mb_paired_improvement_bank as deployed
import mb_reliable_pair_credit as pilot
import mb_tactical_features as tactical
import mb_training_returns as broad
from train_mb_pair_ppo import init
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-tactical-effects"
OUT=league.ROOT/"results"/NAME
RUN=league.ROOT/"runs"/NAME
SOURCES={"broad":broad,"pilot":pilot,"context":context}


def read(source,i):
    with gzip.open(SOURCES[source].path(i),"rb") as file:return pickle.load(file)


def reversal(q):
    a,b,c,d=q
    return bool((a-b)*(c-d)<0 or (a-c)*(b-d)<0)


def refined_candidates():
    selected=[]
    for name in ("pilot","context"):
        potential=[]
        for i in range(SOURCES[name].GAMES):
            for j,r in enumerate(read(name,i)["rows"]):
                if len(r["actions"])!=4:continue
                y=r["outcomes"][:,:,0]
                ok=np.isfinite(y).all(1)
                if ok.sum()>=8 and reversal(y[ok].mean(0)):potential.append([name,i,j])
        selected+=potential[:224]
    return selected


@functools.lru_cache(maxsize=1)
def lookup():
    out={}
    for study,key,tag in ((deployed,"fixtures","validation48"),(coverage,"matrix","validation40")):
        for r in json.loads((study.OUT/"data.json").read_text())[key]:
            i,j=r["spec"] if "spec" in r else (r["index"],r["root"])
            entry=json.loads((study.RUN/"branches"/f"{i}-{j}.json").read_text())
            assert entry["sim"]==r["sim"] and ("context",i,j) not in out
            out["context",i,j]=(np.asarray(entry["deployed"],dtype=np.float32),tag if r["validation"] else "fit")
    return out


@functools.lru_cache(maxsize=1)
def selected():return {tuple(r) for r in json.loads((OUT/"inputs-v3.json").read_text())["refine"]}


def path(source,i):return RUN/"features"/source/f"{i}.pkl.gz"


@torch.no_grad()
def collect(job):
    source,i=job;dest=path(source,i)
    if dest.exists():return
    g=read(source,i)
    own,foe,seat,op,seed,sim,valid=SOURCES[source].fixture(i)
    assert (g["sim"],g["seed"],g["op"])==(sim,seed,op)
    result=[]
    if g["rows"]:
        match=Match();league.league_opponent(match,op,own,foe)
        match.reset(own,foe,sim,seat,preview="native")
        rng=torch.Generator().manual_seed(sim+1020)
        actor=expert.policy(seed,2)
        byrequest={r["request"]:(n,r) for n,r in enumerate(g["rows"])}
        last=max(byrequest)
        for k in range(last+1):
            raw=match.obs()
            pairs,lp=expert.distribution(actor,batch_obs(raw))
            phi=expert.mechanics(match.view,pairs)
            if k in byrequest:
                n,r=byrequest[k]
                np.testing.assert_array_equal(raw["observation"],r["obs"])
                acts=r["actions"]
                if len(acts)>1:
                    f,z=tactical.features(match.view,acts,r["mechanics"])
                    y=r["outcomes"].copy()
                    extra=None
                    if (source,i,n) in selected():
                        saved=match.opponent.generator.get_state()
                        replies=[]
                        for draw in range(24):
                            match.opponent.generator.manual_seed(sim+110030*k+153321*(96+draw))
                            replies.append(match.opponent.order(match.battle.players[match.foe]) if match.battle.needs_action(match.foe) else None)
                        match.opponent.generator.set_state(saved)
                        active=[m.name if m and not m.fainted else None for m in match.view.active_pokemon]
                        out=broad.request(dict(log=match.battle.input_log,turn=match.battle.turn,seat=seat,active=active,
                            key=f"tactical-independent-{sim}-{k}",replies=replies,orders=r["orders"]))
                        extra=np.array([[t if t is not None else [None]*3 for t in d] for d in out],dtype=np.float32)
                        assert extra.shape==(24,4,3)
                    auth,tag=lookup().get((source,i,n),(None,None))
                    result.append(dict(slot=f,joint=z,observed=y,refined=extra,deployed=auth,split=tag,
                        logp=r["logp"].copy(),selected_orders=r["orders"],request=k,turn=r["turn"]))
            if k==last:break
            scores=lp.numpy()+phi@expert.fitted(seed)
            a=torch.multinomial(torch.from_numpy(scores/1.5).softmax(0),1,generator=rng)
            assert not match.step(pairs[int(a)].tolist())[0]
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as stream:
        pickle.dump(dict(rows=result,sim=sim,seed=seed,op=op,own=g["own"],foe=g["foe"],seat=seat,validation=valid),stream,protocol=5)
    tmp.replace(dest)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=20);ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args();init()
    inputs=[Path(__file__),league.ROOT/"scripts/mb_tactical_features.py",OUT/"protocol.md",deployed.OUT/"verified.json",coverage.OUT/"verified.json"]
    refine=refined_candidates()
    if (OUT/"inputs.json").exists():assert refine==json.loads((OUT/"inputs.json").read_text())["refine"]
    previous=OUT/"inputs-v2.json"
    assert refine==json.loads(previous.read_text())["refine"]
    league.write_locked(OUT/"inputs-v3.json",dict(refine=refine,previous=league.v1.filehash(previous),
        compatibility="A forced recharge has no active move. V2 raised before writing an affected fixture. Completed V2 files have identical features.",
        sources={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in inputs}))
    if args.smoke:
        for task in (("broad",2),("pilot",1),tuple(next(x for x in selected() if x[0]=="context")[:2])):collect(task)
        return
    tasks=[(name,i) for name,source in SOURCES.items() for i in range(source.GAMES)]
    rng=np.random.default_rng(792064)
    tasks=[tasks[i] for i in rng.permutation(len(tasks))]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(collect,tasks),1):
            if n%128==0 or n==len(tasks):print(n,"/",len(tasks),flush=True)
    counts=dict(boards=0,refined=0,independent_terminal=0,authentic=0,replicated=0)
    matrix=[]
    for name,i in tasks:
        with gzip.open(path(name,i),"rb") as stream:g=pickle.load(stream)
        matrix.append({k:v for k,v in g.items() if k!="rows"}|dict(source=name,index=i))
        for r in g["rows"]:
            counts["boards"]+=1
            if r["deployed"] is not None:counts["authentic"]+=1
            if r["refined"] is not None:
                y=r["refined"][:,:,0];ok=np.isfinite(y).all(1);counts["refined"]+=1
                counts["independent_terminal"]+=int(np.isfinite(y).sum())
                if ok.any():
                    x=r["observed"][:,:,0];old=x[np.isfinite(x).all(1)].mean(0);new=y[ok].mean(0)
                    def signs(q):
                        a,b,c,d=q
                        return ((np.sign(a-b),np.sign(c-d)),(np.sign(a-c),np.sign(b-d)))
                    counts["replicated"]+=int(any(u==v and u[0]*u[1]<0 for u,v in zip(signs(old),signs(new),strict=True)))
    league.v1.save(OUT/"data.json",dict(**counts,fixtures=matrix));print(counts,flush=True)


if __name__=="__main__":main()

