"""Replay search-PPO training trajectories to label both opposing commands from the learner's view."""
import argparse
import gzip
import json
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mb_benchmark_league as league
import train_mb_search_policy_ppo as source
from train_mb_pair_ppo import init
from vgc_posttrain import Match

NAME="sketch5-mb-reply-credit"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
KINDS=("pass","switch","protect","attack_slot1","attack_slot2","spread","targeted_support","other")
PROTECT={"protect","detect","kingsshield","spikyshield","banefulbunker","silktrap","burningbulwark","obstruct","maxguard"}
def classify(order):
    from poke_env.data import GenData
    words=order.strip().split()
    if words[0] in ("switch","pass"):return KINDS.index(words[0])
    if words[0]!="move":raise ValueError(order)
    move=words[1]
    if move in PROTECT:return KINDS.index("protect")
    meta=GenData.from_gen(9).moves.get(move,{})
    damaging=meta.get("category") in ("Physical","Special")
    target=next((w for w in words[2:] if w in ("1","2")),None)
    if damaging and target:return KINDS.index("attack_slot"+target)
    if damaging and meta.get("target") in ("allAdjacent","allAdjacentFoes","all"):return KINDS.index("spread")
    if target:return KINDS.index("targeted_support")
    return KINDS.index("other")

def path(s,u,k):return RUN/"labels"/f"{s}-{u}-{k}.json"

def replay(job):
    seed,u,k=job;dest=path(*job)
    if dest.exists():return
    with gzip.open(source.shard(*job),"rb") as f:record=pickle.load(f)
    starts={ep["start"]:(n,ep) for n,ep in enumerate(record["episodes"])}
    rows=[]
    for i,frame in enumerate(record["fs"]):
        if i in starts:
            n,ep=starts[i]
            own,foe,side,op,sim=source.fixture(seed,u,k,n)
            assert (Path(own).stem,Path(foe).stem,side,op,sim)==(ep["own"],ep["foe"],ep["side"],ep["op"],ep["sim"])
            match=Match();league.league_opponent(match,op,own,foe)
            match.reset(own,foe,sim,side,preview="native")
            assert (match.lineup,match.opponent.lineup)==(ep["lineup"],ep["opp_lineup"])
            order=match.opponent.order
            # Use an instance copy so wrapping the released BC never affects another match.
            import copy
            match.opponent=copy.copy(match.opponent)
            capture=[]
            def observed(view):
                cmd=order(view)
                capture.append(cmd)
                return cmd
            match.opponent.order=observed
        actual=match.obs()
        assert all(np.array_equal(actual[key],frame[0][key]) for key in actual),(job,i,ep)
        action=frame[1][record["choices"][i][record["a"][i]]].tolist()
        capture.clear()
        pending=match.battle.needs_action(match.foe)
        done,reward=match.step(action)
        if pending:
            cmd=capture[0];components=cmd.split(",")
            assert len(components)==2,cmd
            labels=[classify(v) for v in components]
        else:cmd=None;labels=None
        rows.append(dict(index=i,sim=sim,own=ep["own"],foe=ep["foe"],op=op,side=side,labels=labels,order=cmd))
        if done:assert ep["terminal"]==reward
    league.v1.save(dest,rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=10);ap.add_argument("--shards",type=int,default=64)
    args=ap.parse_args();init()
    jobs=[(s,u,k) for u in range(2) for k in range(args.shards) for s in source.parent.SEEDS]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for n,_ in enumerate(pool.map(replay,jobs),1):
            if n%32==0 or n==len(jobs):print(n,"/",len(jobs),flush=True)
    nobs=ncommands=0;matrix={}
    for job in jobs:
        rows=json.loads(path(*job).read_text());nobs+=len(rows);ncommands+=sum(r["labels"] is not None for r in rows)
        for r in rows:matrix[r["sim"]]=(r["own"],r["foe"],r["op"],r["side"])
    league.v1.save(OUT/f"coverage-{args.shards}.json",dict(observations=nobs,simultaneous=ncommands,fixtures=matrix,kinds=KINDS))
    print(nobs,ncommands,flush=True)

if __name__=="__main__":main()

