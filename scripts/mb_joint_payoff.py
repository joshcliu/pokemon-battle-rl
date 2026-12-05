"""Measure the terminal payoff of both players' simultaneous joint orders on real positions."""
import argparse
import atexit
import functools
import hashlib
import json
import os
import selectors
import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import to_id_str

import mb_mixed_rollin as mixed
from vgc_posttrain import players

cross=mixed.cross
data,league=cross.data,cross.league
NAME="sketch5-mb-joint-payoff"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
DRAWS=4


def init():
    cross.compatibility.study.RUN=RUN
    cross.compatibility.init()


@functools.lru_cache(maxsize=1)
def helper():
    old=cross.incumbent.helper("modalreply").read_text()
    decoder=data.ROOT/"simulator/league_reply_decode.cjs"
    assert old.count(json.dumps(str(decoder)))==1
    dest=RUN/"public-payoffs.cjs"
    temp=dest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(old.replace(json.dumps(str(decoder)),json.dumps(str(data.ROOT/"simulator/league_payoff_replies.cjs"))))
    temp.replace(dest)
    return dest


class ReplyService(data.Service):
    def __init__(self):
        self.proc=subprocess.Popen([data.node_binary(),str(data.ROOT/"simulator/league_payoff_engine.cjs"),
            str(data.CACHE/"showdown"),str(helper())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.ready=selectors.DefaultSelector();self.ready.register(self.proc.stdout,selectors.EVENT_READ)
        self.response_model=None;self.loaded="unset";self.check=False;self.last=None;self.collect=True
        atexit.register(self.close)


@functools.lru_cache(maxsize=1)
def service():return ReplyService()


def policy(s,own,foe):
    with patch.object(data,"service",service):
        return data.policy(s,own,foe,cross.incumbent.ev.gate.fitted(s),collect=True)


def describe(raw,s,view,res,record):
    stored=service().last
    if record is None or stored is None:return None
    public,moves,roster,n=stored
    top=public["top"]
    if len(top)!=2 or n<2 or public["worlds"]<1:return None
    b=mixed.options(raw,s,view,res,record)
    if b is None:return None
    mass=[v for cmd,v in top]
    assert 0<mass[1]<=mass[0] and sum(mass)<=1+1e-8
    b.update(replies=[cmd for cmd,v in top],mass=mass,reply_worlds=public["worlds"],moves=moves,roster=roster)
    return b


def rootpath(i):return RUN/"roots"/f"{i}.pkl.gz"
def endpath(i,k,d,j):return RUN/"endings"/f"{i}-{k}-{d}-{j}.json"


@functools.lru_cache(maxsize=24)
def root(i):return data.load_gzip(rootpath(i))


def signature(command):
    parts=[]
    for slot in command.lower().split(","):
        w=slot.strip().split();verb=w[0]
        if verb=="move":
            parts.append((verb,to_id_str(w[1]),next((x for x in w[2:] if x in ("-2","-1","1","2")),"0"),"mega" in w))
        elif verb=="switch":parts.append((verb,to_id_str(" ".join(w[1:]))))
        else:parts.append((verb,))
    return tuple(parts)


def resolve(m,seed,commands):
    view=m.battle.players[m.foe]
    options,_=data.context.ei.distribution(data.context.ei.policy(seed,2),league.observe(m,view))
    wanted={signature(c) for c in commands}
    found={}
    for pair in options.tolist():
        rendered=league.text_choice(view,pair).removeprefix("/choose ")
        k=signature(rendered)
        if k in wanted:found[k]=rendered
        if len(found)==len(wanted):break
    return [found.get(signature(c)) for c in commands]


@torch.no_grad()
def collect(r):
    i=r["index"]
    if rootpath(i).exists():return
    orig=cross.root(i)
    opponent_lineup=orig["opponent_lineup"] if "opponent_lineup" in orig else orig["opp_lineup"]
    actor=policy(r["seed"],r["own"],r["foe"])
    m=data.Match(independent=True);league.league_opponent(m,r["op"],r["own"],r["foe"])
    boards={};exclusions={};seen=set()
    try:
        for key,old in orig["boards"].items():
            req=old["request"]
            if req in seen:continue
            seen.add(req)
            m.reset(r["own"],r["foe"],orig["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(orig["lineup"],opponent_lineup)
            for step in old["prefix"]:m.battle.step(step["choices"])
            assert cross.replay.observation(m)==old["digest"] and m.battle.turn==old["turn"]
            if not m.battle.needs_action(m.foe):
                exclusions[str(req)]="no simultaneous reply";continue
            raw=data.batch_obs(m.obs());kept={}
            def capture(*args):
                res,record=mixed.search.capture(*args)
                assert record["actions"]==old["shortlist"]
                np.testing.assert_allclose(record["base"],old["all_scores"],atol=1e-9,rtol=0)
                b=describe(raw,r["seed"],m.view,res,record)
                if b is not None:kept.update(b)
                return res
            with patch.object(league,"plan",capture):
                actor(m,m.view,raw)
            if not kept:
                exclusions[str(req)]="public top two or crossed orders unavailable";continue
            orders=resolve(m,r["seed"],kept["replies"])
            if any(cmd is None for cmd in orders):
                exclusions[str(req)]="public top two not both executable";continue
            assert orders[0]!=orders[1]
            torch.manual_seed(orig["sim"]+700000000);m.opponent.generator.manual_seed(orig["sim"]+700000000)
            actual=m.opponent.order(m.battle.players[m.foe])
            kept.pop("embedding");kept["embeddings"]={s:cross.embedding.semantic(s,raw,kept["actions"]) for s in data.SEEDS}
            kept.update(prefix=old["prefix"],digest=old["digest"],turn=old["turn"],request=req,
                        executable=orders,actual=actual)
            boards[str(req)]=kept
    finally:m.battle.close()
    data.save_gzip(rootpath(i),dict(**r,sim=orig["sim"],lineup=orig["lineup"],opp_lineup=opponent_lineup,
                                  boards=boards,exclusions=exclusions))


@torch.no_grad()
def finish(task):
    i,k,d,j=task;dest=endpath(i,k,d,j)
    if dest.exists():return
    r=root(i);b=r["boards"][k]
    s,own,foe,sim,seat,op=(r[t] for t in ("seed","own","foe","sim","seat","op"))
    play=cross.incumbent.policy(s,own,foe,"modalreply")
    with patch.object(data.old.probe,"RUN",RUN):m=data.old.probe.branch_match()
    m.opponent=players()[1];league.league_opponent(m,op,own,foe)
    original=m.opponent.order
    h=hashlib.sha256(f"payoff-{sim}-{k}-{d}".encode()).digest();results=[]
    try:
        for a in b["actions"]:
            m.reset(own,foe,sim,seat,preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for prefix in b["prefix"]:m.battle.step(prefix["choices"])
            assert m.battle.turn==b["turn"] and cross.replay.observation(m)==b["digest"] and m.battle.needs_action(m.foe)
            m.requests=len(b["prefix"]);m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",h[:8]))))
            rngseed=int.from_bytes(h[8:12],"little");torch.manual_seed(rngseed);m.opponent.generator.manual_seed(rngseed)
            queue=[b["executable"][j]]
            def forced(v):return queue.pop() if queue else original(v)
            with patch.object(m.opponent,"order",forced):done,reward=m.step(a)
            assert not queue
            while not done:done,reward=m.step(play(m,m.view,data.batch_obs(m.obs())))
            results.append((1+reward)/2)
    finally:m.battle.close()
    league.write_locked(dest,dict(index=i,key=k,draw=d,reply=j,cmd=b["executable"][j],digest=b["digest"],
                                  orders=b["orders"],scores=results))


def pool(fn,tasks,jobs):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from multiprocessing import get_context
    rng=np.random.default_rng(32479231)
    with ProcessPoolExecutor(jobs,mp_context=get_context("spawn"),initializer=init) as workers:
        futures=[workers.submit(fn,tasks[i]) for i in rng.permutation(len(tasks))]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%64==0 or n==len(futures):print(n,"/",len(futures),flush=True)


def run(stage,jobs):
    RUN.mkdir(parents=True,exist_ok=True);init()
    cases=cross.fixtures()
    files=[Path(__file__),OUT/"protocol.md",cross.OUT/"collection.json",Path(mixed.__file__),helper(),
           *[data.ROOT/"simulator"/f for f in ("league_payoff_replies.cjs","league_payoff_engine.cjs","league_reply_decode.cjs")],
           *[cross.incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    if stage=="smoke":
        collect(cases[0]);print("reproduced",cases[0]["index"],len(root(cases[0]["index"])["boards"]),flush=True);return
    if stage=="roots":
        pool(collect,[r for r in cases if not rootpath(r["index"]).exists()],jobs)
        matrix=[]
        for r in cases:
            g=root(r["index"]);matrix.append({**{k:v for k,v in g.items() if k!="boards"},
              "boards":{k:{t:b[t] for t in ("digest","turn","request","orders","replies","mass","executable","actual")} for k,b in g["boards"].items()}})
        league.write_locked(OUT/"matrix.json",matrix)
        print("usable",sum(len(r["boards"]) for r in matrix),"positions",flush=True);return
    with patch.object(data.old.probe,"RUN",RUN):data.old.probe.write_bridge()
    tasks=[(r["index"],k,d,j) for r in data.read(OUT/"matrix.json") for k in r["boards"] for d in range(DRAWS) for j in range(2)]
    pool(finish,[t for t in tasks if not endpath(*t).exists()],jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("smoke","roots","endings"));p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args();run(a.stage,a.jobs)

