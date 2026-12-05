"""Select a fixed opponent-response decoder on training rosters and test it once on the league."""
import argparse
import functools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_joint_response as reference

ev=reference.ev
data=ev.data
league=data.league
OUT=data.ROOT/"results/sketch5-mb-reply-selection"
RUN=data.ROOT/"runs/sketch5-mb-reply-selection"
ARMS={"modalreply":"modal","stratifiedreply":"stratified"}
BASE_HELPER=data.helper


@functools.lru_cache(maxsize=2)
def helper(arm):
    source=BASE_HELPER().read_text()
    start=source.index("  const ordered=(xs,salt)=>")
    end=source.index("\n}",start)
    assert "for(const y of ordered(ys," in source[start:end]
    lib=json.dumps(str(data.ROOT/"simulator/league_reply_decode.cjs"))
    change=f'  return require({lib}).choose(b,choices,key,uniform,{json.dumps(ARMS[arm])});'
    dest=RUN/f"{arm}.cjs";tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(source[:start]+change+source[end:]);tmp.replace(dest)
    return dest


@functools.lru_cache(maxsize=2)
def backend(arm):
    with patch.object(data,"helper",lambda:helper(arm)):
        return data.Service()


def policy(seed,own,foe,arm):
    if arm=="learnedreply":return data.policy(seed,own,foe,ev.gate.fitted(seed))
    with patch.object(data,"service",lambda:backend(arm)):
        return data.policy(seed,own,foe,ev.gate.fitted(seed))


def trial_path(arm,r,j):return RUN/"trials"/arm/f"{r['index']}-{j}.json"


@torch.no_grad()
def trial(job):
    arm,r,j=job
    dest=trial_path(arm,r,j)
    if dest.exists():return
    assert r["validation"]
    archived=data.load_gzip(data.filename(r,j))
    own,foe,seat,seed,op,sim=(archived[k] for k in ("own","foe","seat","seed","op","sim"))
    act=policy(seed,own,foe,arm)
    m=data.Match();league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native")
    assert (m.lineup,m.opponent.lineup)==(archived["lineup"],archived["opponent_lineup"])
    torch.manual_seed(sim+700000000)
    while True:
        done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.v1.save(dest,dict(**r,arm=arm,rep=j,sim=sim,reward=reward,turns=m.battle.turn,lineup=m.lineup,opp_lineup=m.opponent.lineup))


def versions(arm,seed):
    files=[Path(__file__),data.ROOT/"simulator/league_reply_decode.cjs",helper(arm),OUT/"protocol.md",
        data.OUT/"versions"/f"learnedreply-{seed}.json",OUT/"selection.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(r.relative_to(data.ROOT)):league.v1.filehash(r) for r in files})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe,arm)
    with patch.object(league,"battle_policy",factory):league.play(task)


def select(jobs):
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    arms=["learnedreply",*ARMS]
    refs=(Path(__file__),OUT/"protocol.md",data.ROOT/"simulator/league_reply_decode.cjs",
        *[helper(a) for a in ARMS],*[ev.train.checkpoint(s) for s in data.SEEDS])
    league.write_locked(OUT/"inputs.json",dict(fixtures=fixtures,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    todo=[(a,r,j) for a in arms for r in fixtures for j in range(2) if not trial_path(a,r,j).exists()]
    rng=np.random.default_rng(671147)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for n,_ in enumerate(pool.map(trial,[todo[i] for i in rng.permutation(len(todo))]),1):
            if n%48==0 or n==len(todo):print(n,"/",len(todo),flush=True)
    weights=data.read(league.OUT/"weights.json")["weights"]
    per={};weighted=np.zeros(3);boot=np.zeros((20000,3));matrix=[]
    for op,w in weights.items():
        group=[r for r in fixtures if r["op"]==op];vals=[]
        for r in group:
            z=[]
            for j in range(2):
                records=[data.read(trial_path(a,r,j)) for a in arms]
                assert all((v["sim"],v["lineup"],v["opp_lineup"])==(records[0]["sim"],records[0]["lineup"],records[0]["opp_lineup"]) for v in records)
                z.append([(1+v["reward"])/2 for v in records])
                matrix.append(dict(**r,rep=j,sim=records[0]["sim"],lineup=records[0]["lineup"],opp_lineup=records[0]["opp_lineup"],scores=dict(zip(arms,z[-1]))))
            vals.append(np.mean(z,0))
        x=np.asarray(vals)
        per[op]=dict(zip(arms,x.mean(0).tolist()))
        weighted+=w*x.mean(0);boot+=w*x[rng.integers(0,len(x),(len(boot),len(x)))].mean(1)
    i=1+int(weighted[2]>weighted[1])
    picked=arms[i] if weighted[i]-weighted[0]>=.01 else None
    result=dict(scores=dict(zip(arms,weighted.tolist())),selected=picked,by_opponent=per,fixtures=matrix,
        paired_95={a:np.quantile(boot[:,j]-boot[:,0],[.025,.975]).tolist() for j,a in enumerate(arms) if j})
    league.write_locked(OUT/"selection.json",result)
    print(result["scores"],"promoted",picked,flush=True)


def screen(jobs):
    selected=data.read(OUT/"selection.json")["selected"];value=None;confirmation=None
    if selected:
        def run(arm,panel):
            with patch.object(reference,"pair",SimpleNamespace(OUT=OUT)),patch.object(reference,"play",play),patch.object(reference,"version",versions):
                reference.run(arm,panel,jobs)
        run(selected,"screen")
        value=ev.evaluation.verify(selected,"screen",640)
        value["against_mechanics"]=ev.evaluation.compare(ev.evaluation.label("learnedreply"),ev.evaluation.label(selected),"screen",list(data.SEEDS))
        value["against_context"]=ev.evaluation.compare(ev.CONTEXT,ev.evaluation.label(selected),"screen",list(data.SEEDS))
        if value["weighted_score"]>=.7:
            run(selected,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirmation=ev.evaluation.verify(selected,"confirmation",1280)
    league.v1.save(OUT/"verified.json",dict(selected=selected,screen=value,confirmation=confirmation))
    if value:print(selected,value["weighted_score"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("select","screen"));ap.add_argument("--jobs",type=int,default=18)
    args=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    (select if args.stage=="select" else screen)(args.jobs)

