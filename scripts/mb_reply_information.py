"""Measure an observed-reply diagnostic exclusively on the disjoint training-validation pool."""
import argparse
import atexit
import copy
import functools
import hashlib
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

import mb_contextual_reply_learning as data

OUT=data.ROOT/"results/sketch5-mb-reply-information"
RUN=data.ROOT/"runs/sketch5-mb-reply-information"


def helper():
    with patch.object(data.old_reply,"RUN",RUN):
        src=data.old_reply.helper().read_text()
    original="const learned=rep%4!==3 && learnedReply(b,belief,key);"
    injected="""let known=false;
    if(rep%4!==3 && input.oracle){
      input.coverage.offered++;
      const norm=s=>s.toLowerCase().replace(/[^a-z0-9,-]/g,"");
      const order=input.oracle.split(",");
      if(order.length===2) {
        const parts=order.map((p,j)=>options(b,b.p2,j).find(o=>norm(o.cmd)===norm(p)));
        if(parts.every(Boolean)) known=b.choose("p2",parts.map(p=>p.cmd).join(","));
      }
      if(known)input.coverage.used++;
    }
    const learned=rep%4!==3 && (known || learnedReply(b,belief,key));"""
    assert src.count(original)==1
    dest=RUN/"information-helper.cjs"
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(src.replace(original,injected));tmp.replace(dest)
    return dest


class Service:
    def __init__(self):
        self.proc=subprocess.Popen([data.node_binary(),str(data.ROOT/"simulator/league_reply_information.cjs"),
                    str(data.CACHE/"showdown"),str(helper())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.ready=selectors.DefaultSelector();self.ready.register(self.proc.stdout,selectors.EVENT_READ)
        self.command=None;self.offered=0;self.used=0
        atexit.register(self.close)

    def close(self):
        if self.proc.poll() is None:self.proc.terminate();self.proc.wait()
        self.ready.close()

    def forecast(self,pos,orders,beliefs,depth):
        key=hashlib.sha256(json.dumps(pos,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        payload=dict(key=key,position=pos,orders=orders,beliefs=beliefs,samples=len(beliefs),depth=depth,oracle=self.command)
        self.proc.stdin.write(json.dumps(payload)+"\n");self.proc.stdin.flush()
        if not self.ready.select(90):raise TimeoutError("Diagnostic forecast stalled")
        out=json.loads(self.proc.stdout.readline())
        if "error" in out:raise RuntimeError(out["error"])
        self.offered+=out["coverage"]["offered"];self.used+=out["coverage"]["used"]
        return out["worlds"]


@functools.lru_cache(maxsize=1)
def service():return Service()


def filename(r,rep):return RUN/"games"/f"{r['index']}-{rep}.json"


@torch.no_grad()
def play(task):
    r,rep=task;out=filename(r,rep)
    if out.exists():return
    assert r["validation"]
    record=data.load_gzip(data.filename(r,rep))
    own,foe,side,seed,sim,op=(record[k] for k in ("own","foe","seat","seed","sim","op"))
    backend=service()
    with patch.object(data.league,"backend",lambda kind,role:backend if role=="candidate" else data.SEEN_BASE(kind,role)):
        policy=data.context.policy(seed,own,foe,"heuristic")
    m=data.Match()
    data.league.league_opponent(m,op,own,foe)
    m.opponent=copy.copy(m.opponent)
    original=m.opponent.order
    trials=[]
    for offer in (False,True):
        m.reset(own,foe,sim,side,preview="native")
        assert (m.lineup,m.opponent.lineup)==(record["lineup"],record["opponent_lineup"])
        torch.manual_seed(sim+700000000)
        backend.used=backend.offered=0
        actions=[]
        while True:
            cmd=original(m.battle.players[m.foe]) if m.battle.needs_action(m.foe) else None
            backend.command=cmd if offer else None
            act=policy(m,m.view,data.batch_obs(m.obs()))
            actions.append(dict(turn=m.battle.turn,action=act,order=data.league.text_choice(m.view,act),opposing_order=cmd))
            queue=[cmd] if cmd is not None else []
            def committed(v):return queue.pop(0) if queue else original(v)
            with patch.object(m.opponent,"order",committed):done,reward=m.step(act)
            assert not queue
            if done:break
        if not offer:
            assert reward==record["reward"] and m.battle.turn==record["turns"], (r["index"],rep,op,reward,record["reward"])
            for row in record["rows"]:
                assert actions[row["request"]]["action"]==row["actor"] and actions[row["request"]]["opposing_order"]==row["order"]
        trials.append(dict(actions=actions,reward=reward,turns=m.battle.turn,used=backend.used,offered=backend.offered))
    first=next((j for j,(a,b) in enumerate(zip(trials[0]["actions"],trials[1]["actions"])) if a["action"]!=b["action"]),None)
    data.league.v1.save(out,dict(**r,rep=rep,sim=sim,lineup=m.lineup,opponent_lineup=m.opponent.lineup,
                        trials=trials,first_changed_request=first))


def main(jobs):
    data.init();RUN.mkdir(parents=True,exist_ok=True)
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    assert len(fixtures)==64
    refs=[Path(__file__),OUT/"protocol.md",data.OUT/"data.json",helper(),data.ROOT/"simulator/league_reply_information.cjs",
          *[data.context.checkpoint(s) for s in data.SEEDS]]
    data.league.write_locked(OUT/"inputs.json",dict(files={str(p.relative_to(data.ROOT)):data.league.v1.filehash(p) for p in refs},fixtures=fixtures))
    order=np.random.default_rng(62191).permutation(128)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for n,_ in enumerate(pool.map(play,[(fixtures[int(i)//2],int(i)%2) for i in order]),1):
            if n%16==0:print(n,"/ 128",flush=True)
    games=[data.read(filename(r,j)) for r in fixtures for j in range(2)]
    weights=data.read(data.league.OUT/"weights.json")["weights"];metrics={};point=np.zeros(2)
    boot=np.zeros((20000,2));rng=np.random.default_rng(173804)
    for op,w in weights.items():
        vals=[[(1+g["trials"][0]["reward"])/2,(1+g["trials"][1]["reward"])/2] for g in games if g["op"]==op]
        x=np.asarray(vals).reshape(-1,2,2).mean(1)
        point+=w*x.mean(0);boot+=w*x[rng.integers(0,len(x),(len(boot),len(x)))].mean(1)
        metrics[op]=dict(games=len(vals),withheld=float(x[:,0].mean()),observed=float(x[:,1].mean()))
    d=point[1]-point[0];lo,hi=np.quantile(boot[:,1]-boot[:,0],[.025,.975])
    s=sum(g["trials"][1]["used"] for g in games);n=sum(g["trials"][1]["offered"] for g in games)
    data.league.v1.save(OUT/"verified.json",dict(weighted=point.tolist(),delta=float(d),paired_95=[lo,hi],
        applicable_worlds=s,attempted_worlds=n,by_opponent=metrics,
        changed_games=sum(g["trials"][0]["reward"]!=g["trials"][1]["reward"] for g in games),
        first_move_disagreements=sum(g["first_changed_request"] is not None for g in games),fixtures=games))
    md=f"""# Does knowing the opposing move change the result?

Across 128 full validation games, the contextual policy scored {point[0]:.2%} with the opponent's committed simultaneous move withheld and {point[1]:.2%} when its search could use that move. The paired change was {100*d:+.2f} percentage points, with a 95% matchup-bootstrap interval from {100*lo:+.2f} to {100*hi:+.2f}. The actual order could be used in {s:,} of {n:,} eligible hypothetical worlds ({s/n:.2%}).

The controls reproduced the original moves at every logged decision, the native fours, outcome and turn count. The comparison uses 64 roster-disjoint prediction-validation matchups, with two simulator seeds per matchup. Scores use the frozen league opponent weights. The oracle has advance information unavailable to a playing policy. It is a diagnostic of this planner, outside the development leaderboard.

[Exact teams, changed choices and paired outcomes](verified.json) · [Protocol](protocol.md)
"""
    (OUT/"README.md").write_text(md);print(md,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=8)
    main(ap.parse_args().jobs)

