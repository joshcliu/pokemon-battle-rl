"""Search-based action selection, stochastic PPO trajectories and matched branch observations."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_belief_actor_model as net

exp,actor,data,league,inc=net.exp,net.actor,net.data,net.league,net.exp.inc


@functools.lru_cache(maxsize=1)
def neural_service():
    text=inc.helper("modalreply").read_text()
    old=json.dumps(str(data.ROOT/"simulator/league_reply_decode.cjs"))+').choose(b,choices,key,uniform,"modal");'
    new=json.dumps(str(data.ROOT/"simulator/belief_ppo_reply.cjs"))+').choose(b,choices,key,uniform,"modal",belief);'
    assert text.count(old)==1
    helper=exp.RUN/"public-belief-helper.cjs"
    tmp=helper.with_suffix(f".{os.getpid()}.pending");tmp.write_text(text.replace(old,new));tmp.replace(helper)
    with patch.object(data,"helper",lambda:helper):return data.Service()


def policy(seed,arm,u,own,foe,sample=None,rows=None,parity=False):
    guided=arm in exp.GUIDED
    core=exp.GUIDED.get(arm,arm)
    if arm=="incumbent":return inc.policy(seed,own,foe,"modalreply")
    assert core in exp.ARMS
    model=net.frozen(seed,core,u)
    use_belief=core!=exp.ARMS[0]
    if guided:
        with patch.object(inc,"backend",lambda _:neural_service()):base=inc.policy(seed,own,foe,"modalreply")
    else:base=inc.policy(seed,own,foe,"modalreply")
    def act(m,view,raw):
        info,sheet=exp.information(m)
        b=net.boards(seed,[raw["observation"][0].numpy()],[info])[0]
        pub=net.batch([b],False)
        previous=actor.ei.public_beliefs
        def beliefs(*args,**kwargs):
            result=previous(*args,**kwargs)
            if guided:
                logp,_=model.forecast(pub,model.encode(pub))
                entry=dict(sheet=sheet,mass=logp[0].exp().flatten().tolist())
                result=[dict(x,publicPrediction=entry) for x in result]
            return result
        def select(*args):
            res=data.ORIGINAL_PLANNER(*args)
            ids=res["ids"]
            if ids is None:
                orders=np.array([res["action"]],np.int64)
                base_scores=np.zeros(1,np.float32)
                mechanics=np.zeros((1,net.MECH),np.float32)
            else:
                ids=list(ids)
                pairs=res["pairs"][ids]
                orders=pairs.numpy().astype(np.int64)
                v=np.asarray(res["values"])+res["gap"]
                base_scores=((v-v.max())/exp.TEMP).astype(np.float32)
                mechanics=actor.ei.mechanics(view,pairs).astype(np.float32)
            f=dict(**b,actions=orders,mechanics=mechanics,base=base_scores)
            z,value,_=model(net.batch([f]),use_belief)
            logp=z[0].log_softmax(0)
            k=int(logp.argmax()) if sample is None else torch.multinomial(logp.exp(),1,generator=sample).item()
            chosen=orders[k].tolist()
            if parity:assert chosen==res["action"]
            if rows is not None:rows.append(dict(frame=f,k=k,old=float(logp[k]),value=float(value),searched=ids is not None))
            return dict(res,action=chosen)
        with patch.object(league,"plan",select),patch.object(actor.ei,"public_beliefs",beliefs):return base(m,view,raw)
    return act


def rootpath(i):return exp.RUN/"roots"/f"{i}.pkl.gz"


@torch.no_grad()
def root(i):
    dest=rootpath(i)
    if dest.exists():return
    r=actor.study.root(i)
    assert not r["validation"]
    original=data.load_gzip(actor.rootfile(i));states={}
    m=data.Match(independent=True);league.league_opponent(m,r["op"],r["own"],r["foe"])
    try:
        for k,b in r["boards"].items():
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for step in b["prefix"]:m.battle.step(step["choices"])
            assert actor.study.cross.replay.observation(m)==b["digest"]
            info,_=exp.information(m);states[k]={}
            for s in data.SEEDS:
                f=original[k][s]
                np.testing.assert_array_equal(m.obs()["observation"],f["obs"])
                assert f["pairs"].tolist()==b["actions"] and b["actions"][0]==b["original"]
                board=net.boards(s,[f["obs"]],[info])[0];v=np.asarray(b["scores"])
                states[k][s]=dict(**board,actions=f["pairs"].astype(np.int64),mechanics=f["phi"],base=((v-v.max())/exp.TEMP).astype(np.float32))
    finally:m.battle.close()
    data.save_gzip(dest,states)


def rollout_path(s,a,u,k):
    return exp.RUN/"rollouts"/("initial" if u==0 else a)/f"{s}-{u}-{k}.pkl.gz"


@torch.no_grad()
def rollout(task):
    seed,arm,u,k=task
    dest=rollout_path(*task)
    if dest.exists():return
    games=exp.inputs()["rounds"][str(seed)][u][k*4:k*4+4]
    episodes=[]
    for g in games:
        m=data.Match();league.league_opponent(m,g["op"],g["own"],g["foe"])
        generator=torch.Generator().manual_seed(g["sim"]+4333000)
        rows=[];choose=policy(seed,arm,u,g["own"],g["foe"],generator,rows)
        m.reset(g["own"],g["foe"],g["sim"],g["seat"],preview="native")
        torch.manual_seed(g["sim"]+700000000)
        while True:
            sheet=exp.roster(m.view);start=len(m.battle.log);eligible=not any(m.view.force_switch) and m.battle.needs_action(m.foe)
            move=choose(m,m.view,data.batch_obs(m.obs()))
            done,reward=m.step(move)
            rows[-1]["y"]=exp.record_after(m,start,sheet,eligible)
            if done:break
        carry=0.
        for j in reversed(range(len(rows))):
            v=rows[j]["value"];next_v=reward if j==len(rows)-1 else rows[j+1]["value"]
            carry=next_v-v+.95*carry
            rows[j]["adv"]=carry;rows[j]["target"]=carry+v
        episodes.append(dict(**g,rows=rows,reward=reward,lineup=m.lineup,opp_lineup=m.opponent.lineup,turns=m.battle.turn))
    data.save_gzip(dest,episodes)


@torch.no_grad()
def identity(r):
    dest=exp.RUN/"parity"/f"{r['index']}-{r['direction']}.json"
    if dest.exists():return
    s=r["seed"];m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    choose=policy(s,exp.ARMS[1],0,r["own"],r["foe"],parity=True)
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    while True:
        done,reward=m.step(choose(m,m.view,data.batch_obs(m.obs())))
        if done:break
    digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert digest==r["digest"] and reward==r["reward"] and (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
    league.write_locked(dest,dict(**r,verified=True))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("roots","collect","parity"));p.add_argument("--update",type=int,default=0);p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args();data.init()
    if args.stage=="roots":
        bank=actor.manifest()["rounds"]
        ids=sorted({r["index"] for rounds in bank.values() for u in rounds for r in u["roots"]})
        exp.pool(root,[i for i in ids if not rootpath(i).exists()],args.jobs)
    elif args.stage=="parity":
        old=data.read(exp.games.archived.OUT/"identity.json")["games"]
        fixtures={(r["index"],r["direction"]):r for r in data.read(exp.games.OUT/"inputs.json")["matrix"]}
        rows=[dict(**fixtures[r["index"],r["direction"]],**{k:r[k] for k in ("digest","reward","lineup","opp_lineup")}) for r in old]
        exp.pool(identity,rows,min(args.jobs,10))
        league.write_locked(exp.OUT/"parity.json",dict(games=len(rows),fixtures=rows))
    else:
        arms=exp.ARMS if args.update else exp.ARMS[:1]
        tasks=[(s,a,args.update,k) for k in range(exp.GAMES//4) for s in data.SEEDS for a in arms]
        exp.pool(rollout,[t for t in tasks if not rollout_path(*t).exists()],args.jobs)

