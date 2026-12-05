"""Measure the original legal reply distribution on exactly reproduced public trajectories."""
import argparse
import atexit
import functools
import json
import os
import selectors
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_belief_actor_play as play

net,exp,data,league,inc=play.net,play.exp,play.data,play.league,play.inc
NAME="sketch5-mb-residual-reply-ppo"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARMS=("residualreplyonly","residualpairedppo")


@functools.lru_cache(maxsize=1)
def helper():
    text=inc.helper("modalreply").read_text()
    old=json.dumps(str(data.ROOT/"simulator/league_reply_decode.cjs"))+').choose(b,choices,key,uniform,"modal");'
    new=json.dumps(str(data.ROOT/"simulator/belief_reply_residual.cjs"))+').choose(b,choices,key,uniform,"modal",belief);'
    assert text.count(old)==1
    path=RUN/"residual-helper.cjs";tmp=path.with_suffix(f".{os.getpid()}.pending")
    tmp.write_text(text.replace(old,new));tmp.replace(path)
    return path


class AuditService(data.Service):
    def __init__(self):
        self.proc=subprocess.Popen([data.node_binary(),str(data.ROOT/"simulator/belief_reply_audit_engine.cjs"),str(data.CACHE/"showdown"),str(helper())],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.ready=selectors.DefaultSelector()
        self.ready.register(self.proc.stdout,selectors.EVENT_READ)
        self.response_model=None;self.loaded="unset";self.collect=False;self.last=None;self.check=False
        atexit.register(self.close)


@functools.lru_cache(maxsize=1)
def service():return AuditService()


def collect_file(r):return RUN/"worlds"/f"{r['index']}.pkl.gz"


@torch.no_grad()
def replay(r):
    dest=collect_file(r)
    if dest.exists():return
    original=data.load_gzip(exp.example_path(r));s,own,foe=r["seed"],r["own"],r["foe"]
    m=data.Match();league.league_opponent(m,r["op"],own,foe)
    with patch.object(data,"service",service):choose=data.policy(s,own,foe,inc.ev.gate.fitted(s),collect=True)
    m.reset(own,foe,original["sim"],r["seat"],preview="native")
    torch.manual_seed(original["sim"]+700000000)
    records=[];i=0
    while True:
        info,sheet=exp.information(m);raw=m.obs();start=len(m.battle.log)
        eligible=not any(m.view.force_switch) and m.battle.needs_action(m.foe)
        previous=exp.actor.ei.public_beliefs
        def beliefs(*args,**kwargs):
            return [dict(b,replyResidual=dict(sheet=sheet,audit=True)) for b in previous(*args,**kwargs)]
        with patch.object(exp.actor.ei,"public_beliefs",beliefs):a=choose(m,m.view,data.batch_obs(raw))
        observed=service().last
        done,reward=m.step(a)
        y=exp.record_after(m,start,sheet,eligible)
        if (y>=0).any():
            ex=original["rows"][i]
            np.testing.assert_array_equal(raw["observation"],ex["obs"])
            np.testing.assert_array_equal(y,ex["y"])
            np.testing.assert_array_equal(info["history"],ex["history"])
            if observed is not None and observed[0] and observed[3]>=2:
                records.append(dict(row=i,worlds=observed[0]))
            i+=1
        if done:break
    assert i==len(original["rows"]) and (m.lineup,m.opponent.lineup,reward)==(original["lineup"],original["opp_lineup"],original["reward"])
    data.save_gzip(dest,dict(**r,sim=original["sim"],lineup=m.lineup,opp_lineup=m.opponent.lineup,rows=records))


def lock():
    refs=[Path(__file__),OUT/"protocol.md",exp.OUT/"inputs.json",exp.OUT/"public-examples.json",
        data.ROOT/"simulator/belief_reply_residual.cjs",data.ROOT/"simulator/belief_ppo_reply.cjs",data.ROOT/"simulator/belief_reply_audit_engine.cjs",helper()]
    league.write_locked(OUT/"inputs.json",dict(forecast_fixtures=exp.inputs()["forecast_fixtures"],matrix=exp.inputs()["matrix"],
                       hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","collect","audit"));p.add_argument("--jobs",type=int,default=24);args=p.parse_args()
    data.init()
    if args.stage=="lock":lock()
    elif args.stage=="collect":exp.pool(replay,[r for r in exp.inputs()["forecast_fixtures"] if not collect_file(r).exists()],args.jobs)
    else:
        rows=[]
        for r in exp.inputs()["forecast_fixtures"]:
            f=collect_file(r);g=data.load_gzip(f)
            rows.append(dict(**r,sim=g["sim"],lineup=g["lineup"],opp_lineup=g["opp_lineup"],count=len(g["rows"]),sha=league.v1.filehash(f)))
        league.write_locked(OUT/"worlds.json",rows)
        print("comparable public positions",sum(r["count"] for r in rows),flush=True)

