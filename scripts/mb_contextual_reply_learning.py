"""Collect real league replies while the strongest contextual battle actor plays full games."""
import argparse
import atexit
import copy
import functools
import gzip
import hashlib
import json
import multiprocessing
import os
import pickle
import selectors
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import to_id_str

import mb_contextual_credit as context
import mb_neural_continuations as old_reply
import mb_training_returns as bank
import mb_visited_transformer_data as old
from pokemon_rl.battle import node_binary
from pokemon_rl.vgcbench import CACHE
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-contextual-reply-learning"
league=old.league
ROOT=league.ROOT
OUT=ROOT/"results"/NAME
RUN=ROOT/"runs"/NAME
SEEDS=tuple(league.SEEDS)
SEEN_BASE=league.backend
FIT=(30,30,30,83,83)
HELD=(8,8,8,20,20)
ORIGINAL_PLANNER=league.plan


def read(p):return json.loads(p.read_text())


def save_gzip(p,record):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as f:pickle.dump(record,f,protocol=5)
    tmp.replace(p)


def load_gzip(p):
    with gzip.open(p,"rb") as f:return pickle.load(f)


def helper():
    RUN.mkdir(parents=True,exist_ok=True)
    with patch.object(old_reply,"RUN",RUN):
        source=old_reply.helper().read_text()
    line="const logit=belief.logits[i][token];"
    assert source.count(line)==1
    lib=ROOT/"simulator/league_reply_features.cjs"
    source=source.replace(line,"const logit=replyFeatures.adjusted(b,side,i,o,token,belief);")
    output=RUN/"public_options_and_response.cjs"
    tmp=output.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("const replyFeatures=require("+json.dumps(str(lib))+");\n"+source+"\nmodule.exports.options=options;\n")
    tmp.replace(output)
    return output


class Service:
    def __init__(self):
        self.proc=subprocess.Popen([node_binary(),str(ROOT/"simulator/league_reply_engine.cjs"),str(CACHE/"showdown"),str(helper())],
             stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.ready=selectors.DefaultSelector()
        self.ready.register(self.proc.stdout,selectors.EVENT_READ)
        self.response_model=None
        self.loaded="unset"
        self.collect=False
        self.last=None
        self.check=False
        atexit.register(self.close)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        self.ready.close()

    def forecast(self,pos,orders,beliefs,depth):
        key=hashlib.sha256(json.dumps(pos,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        packet=dict(position=pos,orders=orders,beliefs=beliefs,depth=depth,samples=len(beliefs),key=key,collect=self.collect)
        tag=None if self.response_model is None else self.response_model["id"]
        if tag!=self.loaded:
            packet["model"]=self.response_model
            self.loaded=tag
        self.proc.stdin.write(json.dumps(packet)+"\n");self.proc.stdin.flush()
        if not self.ready.select(90):raise TimeoutError("Response forecaster timed out")
        response=json.loads(self.proc.stdout.readline())
        if "error" in response:raise RuntimeError(response["error"])
        if self.check:
            assert self.response_model is None
            archived=SEEN_BASE("heuristic","candidate").forecast(pos,orders,beliefs,depth)
            assert archived==response["worlds"]
        if self.collect:
            self.last=(response["options"],beliefs[0]["moves"],beliefs[0]["roster"],len(response["worlds"]))
        return response["worlds"]


@functools.lru_cache(maxsize=1)
def service():return Service()


def policy(seed,own,foe,parameters=None,collect=False):
    s=service()
    with patch.object(league,"backend",lambda kind,role:s if role=="candidate" else SEEN_BASE(kind,role)):
        actor=context.policy(seed,own,foe,"heuristic")
    def play(match,view,obs):
        s.last=None;s.response_model=parameters;s.collect=collect
        return actor(match,view,obs)
    return play


def fixture_bank():
    # Archive fixture constructors use independently fixed roster pools of 354 and 64.
    from mb_context_credit_data import fixture
    previous={tuple(sorted((r["own"],r["foe"]))) for r in old.pick_fixtures() if r["validation"]}
    selected=[];seen=set()
    quotas={val:dict(zip(league.OPPONENTS,counts,strict=True)) for val,counts in ((False,FIT),(True,HELD))}
    for i in range(5000):
        own,foe,seat,op,seed,_,val=fixture(i)
        pair=tuple(sorted((Path(own).stem,Path(foe).stem)))
        if quotas[val][op]==0 or pair in seen or (val and pair in previous):continue
        seen.add(pair);quotas[val][op]-=1
        selected.append(dict(index=len(selected),archive_index=i,own=own,foe=foe,seat=seat,op=op,seed=seed,validation=val))
        if not any(sum(group.values()) for group in quotas.values()):break
    assert len(selected)==320
    sets=[{r[k] for r in selected if r["validation"]==flag for k in ("own","foe")} for flag in (False,True)]
    assert sets[0].isdisjoint(sets[1])
    return selected


def filename(r,rep):
    return RUN/"games"/f"{r['index']:03d}-{rep}.pkl.gz"


def encode_order(command,moves,roster):
    result=[]
    for slot,part in enumerate(command.split(",")):
        words=part.strip().split()
        if words[0]=="pass":token=0
        elif words[0]=="switch":
            name=to_id_str(" ".join(words[1:]))
            token=next((i+1 for i,x in enumerate(roster) if to_id_str(x)==name),-1)
        elif words[0]=="move":
            name=to_id_str(words[1]);target=next((int(w) for w in words[2:] if w in ("-2","-1","1","2")),0)
            token=7+moves[slot].index(name)*5+target+2+20*("mega" in words) if name in moves[slot] else -1
        else:token=-1
        result.append(token)
    return result if len(result)==2 else [-1,-1]


def compact(worlds):
    # Only legal sampled-world options are serialized.
    width=len(next(row[2] for w in worlds for group in w for row in group))
    n=max(len(group) for w in worlds for group in w)
    ids=np.full((len(worlds),2,n),-1,np.int8)
    lp=np.zeros(ids.shape,np.float16)
    x=np.zeros((*ids.shape,width),np.float16)
    for w,groups in enumerate(worlds):
        for slot,options in enumerate(groups):
            ts=[a[0] for a in options]
            assert len(set(ts))==len(ts)
            for j,(token,prior,feat) in enumerate(options):
                ids[w,slot,j]=token;lp[w,slot,j]=prior;x[w,slot,j]=feat
    assert np.isfinite(x).all() and np.isfinite(lp).all()
    return ids,lp,x


@torch.no_grad()
def collect(task):
    r,rep,smoke=task
    dst=filename(r,rep)
    if dst.exists() and not smoke:return
    own,foe,seat,op,seed=(r[k] for k in ("own","foe","seat","op","seed"))
    sim=1_855_100_000+r["index"]*23+rep
    actor=policy(seed,own,foe,collect=True)
    match=Match();league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700_000_000)
    match.opponent=copy.copy(match.opponent)
    order=match.opponent.order
    actual=[]
    def observed(v):
        cmd=order(v);actual.append(cmd);return cmd
    match.opponent.order=observed
    rows=[]
    service().check=smoke
    for t in range(600):
        public=match.obs();act=actor(match,match.view,batch_obs(public))
        st=service().last
        simultaneous=match.battle.needs_action(match.foe)
        actual.clear();turn=match.battle.turn
        done,reward=match.step(act)
        if st is not None and simultaneous and st[3]>=2:
            opts,moves,roster,_=st
            target=encode_order(actual[0],moves,roster)
            ids,prior,feat=compact(opts)
            rows.append(dict(request=t,turn=turn,order=actual[0],actor=act,target=target,ids=ids,prior=prior,features=feat))
        if done:break
    else:raise RuntimeError(f"Unfinished battle {sim}")
    service().check=False
    if smoke:
        assert rows and any(min(x["target"])>=0 for x in rows)
    save_gzip(dst,dict(**r,rep=rep,sim=sim,lineup=match.lineup,opponent_lineup=match.opponent.lineup,
                       reward=reward,turns=match.battle.turn,rows=rows))
    return len(rows)


def init():
    old.probe.init()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("smoke","collect"))
    ap.add_argument("--jobs",type=int,default=32)
    args=ap.parse_args();init()
    fixtures=fixture_bank()
    files=(Path(__file__),ROOT/"simulator/league_reply_features.cjs",ROOT/"simulator/league_reply_engine.cjs",helper(),
           OUT/"protocol.md",old.OUT/"data-inputs.json",league.OUT/"protocol.json",ROOT/"scripts/mb_contextual_credit.py",
           *[context.checkpoint(s) for s in SEEDS])
    league.write_locked(OUT/"collection-inputs-v2.json",dict(fixtures=fixtures,hashes={str(p.relative_to(ROOT)):league.v1.filehash(p) for p in files}))
    if args.stage=="smoke":
        selected=[next(r for r in fixtures if r["seat"]==seat and r["op"]==op) for seat,op in (("p1",league.OPPONENTS[0]),("p2",league.OPPONENTS[-1]))]
        for r in selected:print("exact public forecasts, requests",collect((r,0,True)),flush=True)
        return
    tasks=[(r,rep,False) for r in fixtures for rep in range(2) if not filename(r,rep).exists()]
    rng=np.random.default_rng(9156720)
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(collect,[tasks[i] for i in rng.permutation(len(tasks))]),1):
            if n%32==0 or n==len(tasks):print(n,"/",len(tasks),flush=True)
    matrix=[]
    for r in fixtures:
        for rep in range(2):
            item=load_gzip(filename(r,rep))
            matrix.append({k:v for k,v in item.items() if k!="rows"}|dict(observed=len(item["rows"]),sha256=league.v1.filehash(filename(r,rep))))
    league.v1.save(OUT/"data.json",dict(games=len(matrix),positions=sum(r["observed"] for r in matrix),fixtures=matrix))
    print("complete",len(matrix),sum(r["observed"] for r in matrix),flush=True)


if __name__=="__main__":main()

