"""Obtain targets for every joint command from a training-only advance-information planner."""
import argparse
import copy
import functools
import gzip
import json
import multiprocessing
import os
import selectors
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_joint_response as reference
import mb_reply_information as info

ev=reference.ev
data=ev.data
gate=ev.gate
league=data.league
OUT=data.ROOT/"results/sketch5-mb-privileged-joint-teacher"
RUN=data.ROOT/"runs/sketch5-mb-privileged-joint-teacher"
ARMS=("teacherally","teacherpair")
ROUTES=("public","teacher")


@functools.lru_cache(maxsize=4)
def helper(seed):
    nominal=reference.helper("jointmarginal",seed).read_text()
    ref=info.helper().read_text()
    start=ref.index("    let known=false;");end=ref.index("    if(!learned &&",start)
    line="    const learned=rep%4!==3 && learnedReply(b,belief,key);\n"
    assert nominal.count(line)==1 and ref[start:end].count("coverage.used")==1
    src=nominal.replace(line,ref[start:end])
    # This dedicated process uses the ordinary fitted response model when an observed order is unavailable.
    src+="\nreplyFeatures.setModel("+json.dumps(ev.gate.fitted(seed))+");\n"
    dest=RUN/f"teacher-{seed}.cjs";tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(src);tmp.replace(dest)
    return dest


_single={}
def teacher_service(seed):
    if seed in _single:return _single[seed]
    for v in _single.values():v.close()
    _single.clear();path=helper(seed)
    with patch.object(info,"helper",lambda:path):_single[seed]=info.Service()
    return _single[seed]


def public_policy(seed,own,foe):
    with patch.object(data,"service",lambda:reference.service("jointmarginal",seed)):
        return data.policy(seed,own,foe,gate.fitted(seed))


@torch.no_grad()
def semantic(seed,raw,actions):
    model,encoder=data.context.trained(seed)
    pairs=torch.as_tensor(actions,dtype=torch.long)[None]
    feat=torch.zeros(1,len(actions),len(data.context.previous.FEATURES))
    tokens=data.context.contextual(encoder,raw["observation"]);singles=[]
    with model.single.register_forward_hook(lambda m,args,y:singles.append(y[0].numpy())):
        model(tokens,raw["observation"],pairs,feat,encoder)
    return np.stack(singles).astype(np.float16)


def filename(r,route):return RUN/"games"/f"{r['index']}-{route}.pkl.gz"


@torch.no_grad()
def collect(job):
    r,route=job;dest=filename(r,route)
    if dest.exists():return
    own,foe,seed,side,op=(r[k] for k in ("own","foe","seed","seat","op"))
    sim=1_292_700_000+37*r["index"]
    public=public_policy(seed,own,foe)
    service=teacher_service(seed)
    with patch.object(league,"backend",lambda kind,role:service if role=="candidate" else data.SEEN_BASE(kind,role)):
        teacher=data.context.policy(seed,own,foe,"heuristic")
    m=data.Match();league.league_opponent(m,op,own,foe)
    m.opponent=copy.copy(m.opponent);order=m.opponent.order
    m.reset(own,foe,sim,side,preview="native");torch.manual_seed(sim+700000000)
    service.used=service.offered=0;rows=[];n=0
    while True:
        cmd=order(m.battle.players[m.foe]) if m.battle.needs_action(m.foe) else None
        service.command=cmd
        raw=data.batch_obs(m.obs());state={};oracle={}
        def capture(*args):
            result,record=data.old.search_value.capture(*args)
            if record:state.update(record)
            return result
        def observe(*args):
            z=data.ORIGINAL_PLANNER(*args)
            if z["ids"] is not None:oracle.update(actions=z["pairs"][z["ids"]].tolist(),values=z["values"]+z["gap"])
            return z
        with patch.object(league,"plan",capture):a=public(m,m.view,raw)
        with patch.object(league,"plan",observe):b=teacher(m,m.view,raw)
        if state and oracle and cmd:
            assert state["actions"]==oracle["actions"] and a==state["actions"][np.argmax(state["base"])]
            assert b==oracle["actions"][np.argmax(oracle["values"])]
            rows.append(dict(request=n,turn=m.battle.turn,digest=gate.observation(m),actual=cmd,actions=state["actions"],
                public=np.array(state["base"]),teacher=np.array(oracle["values"]),forecast=np.asarray(state["features"],np.float32),
                semantics={k:semantic(k,raw,state["actions"]) for k in data.SEEDS}))
        queue=[cmd] if cmd is not None else []
        def committed(v):return queue.pop(0) if queue else order(v)
        with patch.object(m.opponent,"order",committed):done,reward=m.step(a if route=="public" else b)
        assert not queue;n+=1
        if done:break
    data.save_gzip(dest,dict(**r,route=route,sim=sim,rows=rows,requests=n,turns=m.battle.turn,reward=reward,
        offered=service.offered,used=service.used,lineup=m.lineup,opp_lineup=m.opponent.lineup))


def main(jobs):
    data.init();RUN.mkdir(parents=True,exist_ok=True)
    fixtures=gate.selected()
    refs=[Path(__file__),OUT/"protocol.md",Path(info.__file__),data.ROOT/"simulator/league_reply_information.cjs",
          *[helper(s) for s in data.SEEDS],*[reference.pair.OUT/"versions"/f"jointmarginal-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(fixtures=fixtures,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    tasks=[(r,route) for r in fixtures for route in ROUTES if not filename(r,route).exists()]
    rng=np.random.default_rng(358991)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for i,_ in enumerate(pool.map(collect,[tasks[k] for k in rng.permutation(len(tasks))]),1):
            if i%32==0 or i==len(tasks):print(i,"/",len(tasks),flush=True)
    matrix=[]
    for r in fixtures:
        original=None
        for route in ROUTES:
            p=filename(r,route);g=data.load_gzip(p)
            match=[g["sim"],g["lineup"],g["opp_lineup"]]
            if original is not None:assert original==match
            original=match
            rec={k:v for k,v in g.items() if k!="rows"}
            matrix.append(dict(**rec,observed=len(g["rows"]),sha256=league.v1.filehash(p)))
    league.v1.save(OUT/"data.json",dict(fixtures=matrix))
    print("complete",len(matrix),sum(f["observed"] for f in matrix),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=16)
    main(ap.parse_args().jobs)

