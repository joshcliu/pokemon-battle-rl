"""Test both real within-turn coordination and a marginally matched control."""
import argparse
import functools
import json
import os
from pathlib import Path
from unittest.mock import patch

import eval_mb_contextual_replies as ev
import train_mb_joint_response as pair

data=ev.data
league=ev.league
MODES={"jointconditional":"conditional","jointmarginal":"marginal"}
BASE_HELPER=data.helper


@functools.lru_cache(maxsize=8)
def helper(arm,seed):
    spec=data.read(pair.checkpoint(seed))
    mode=MODES[arm]
    source=BASE_HELPER().read_text()
    first='for(const x of ordered(choices[0],key+"-0")){'
    second='for(const y of ordered(ys,key+"-1")){'
    assert source.count(first)==source.count(second)==1
    library=json.dumps(str(data.ROOT/"simulator/league_joint_response.cjs"))
    modifier='const adjust=require('+library+').conditioning(b,side,choices,'+json.dumps(spec["theta"])+','+json.dumps(mode)+');'
    source=source.replace(first,modifier+'\n  '+first).replace(second,'for(const y of ordered(ys.map(y=>adjust(x,y)),key+"-1")){')
    pair.RUN.mkdir(parents=True,exist_ok=True)
    dest=pair.RUN/f"helper-{arm}-{seed}.cjs"
    temp=dest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(source);temp.replace(dest)
    return dest


_last_service={}


def service(arm,seed):
    key=(arm,seed)
    if key in _last_service:return _last_service[key]
    for other in _last_service.values():other.close()
    _last_service.clear()
    path=helper(arm,seed)
    with patch.object(data,"helper",lambda:path):
        _last_service[key]=data.Service()
    return _last_service[key]


def version(arm,seed):
    files=[Path(__file__),Path(pair.__file__),Path(ev.__file__),pair.OUT/"protocol.md",pair.checkpoint(seed),
        data.OUT/"versions"/f"learnedreply-{seed}.json",data.ROOT/"simulator/league_joint_response.cjs",helper(arm,seed)]
    dest=pair.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
        with patch.object(data,"service",lambda:service(arm,seed)):
            return data.policy(seed,own,foe,ev.gate.fitted(seed))
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def run(arm,panel,jobs):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from types import SimpleNamespace
    if arm=="parent":return ev.run("parent",panel,jobs)
    for seed in data.SEEDS:version(arm,seed)
    label=ev.evaluation.label(arm)
    args=SimpleNamespace(mode="heuristic",label=label,checkpoint=str(pair.OUT/"versions"/(arm+"-{seed}.json")),
                         seeds=data.SEEDS,panel=panel)
    _,jobspec=league.prepare(args)
    pending=[]
    for t in jobspec:
        _,_,s,shift,i,d,op,*_=t
        if not (league.RUN/"games"/label/f"{s}-{shift}-{i}-{d}-{op}.json").exists():pending.append(t)
    pending.sort(key=lambda t:(t[2],-league.OPPONENTS.index(t[6]),t[4],t[5]))
    with ProcessPoolExecutor(jobs,mp_context=get_context("spawn"),initializer=data.init) as pool:
        for n,_ in enumerate(pool.map(play,[(arm,t) for t in pending]),1):
            if n%64==0 or n==len(pending):print(arm,n,"/",len(pending),flush=True)


def main(arm,jobs):
    data.init()
    run(arm,"screen",jobs)
    score=ev.evaluation.verify(arm,"screen",640)
    for key,reference in (("context",ev.CONTEXT),("separate",ev.evaluation.label("learnedreply"))):
        score["against_"+key]=ev.evaluation.compare(reference,ev.evaluation.label(arm),"screen",list(data.SEEDS))
    confirmation=None
    if score["weighted_score"]>=.7:
        run(arm,"full",jobs);run("parent","full",jobs)
        with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirmation=ev.evaluation.verify(arm,"confirmation",1280)
    league.v1.save(pair.OUT/f"{arm}.json",dict(screen=score,confirmation=confirmation))
    print(arm,score["weighted_score"],score["against_separate"]["paired_95_ci"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("arm",choices=MODES);ap.add_argument("--jobs",type=int,default=18)
    args=ap.parse_args();main(args.arm,args.jobs)

