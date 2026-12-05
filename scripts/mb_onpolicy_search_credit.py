"""Collect on-policy shortlist decisions and matched counterfactual terminal outcomes."""
import argparse
import struct
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_search_guided_heads as prior

data,s,league=prior.data,prior.s,prior.league
source,archived=prior.width.source,prior.study
NAME="sketch5-mb-onpolicy-search-credit"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,SECOND,PG,BRANCH=prior.JOINT,prior.SEP,"onpolicyoffermassppo","onpolicyofferbranchppo"
ARMS=(BASE,SECOND,PG,BRANCH)
INITIAL="sharedinitial"
LOG_PRIOR=np.log(np.array([.5,.25,.25],np.float32))


def lock():
    pools=data.read(s.OUT/"inputs.json")
    train,valid=pools["training_teams"],pools["validation_teams"]
    dev=data.read(league.v1.OUT/"development.json")
    final=data.read(league.v1.OUT/"rosters.json")
    hashes=[{league.v1.filehash(data.ROOT/p) for p in group} for group in (train,valid,dev["a"]+dev["b"],final["test_a"]+final["test_b"])]
    assert all(hashes[i].isdisjoint(hashes[j]) for i in range(4) for j in range(i))
    used=set()
    for folder in (prior.OUT,prior.width.OUT,prior.heads.OUT,source.OUT,archived.prior.OUT,
                   archived.prior.fallen.OUT,archived.prior.conservative.OUT,source.incumbent.study.OUT,s.OUT,source.recent.OUT):
        d=data.read(folder/"inputs.json")
        for group in ("cases","matrix"):
            used.update(tuple(sorted((r["own"],r["foe"]))) for r in d.get(group,[]))
    for group in (data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
                  data.read(source.parent.OUT/"native-order-lock.json")["matrix"]):
        used.update(tuple(sorted((r["own"],r["foe"]))) for r in group)
    rng=np.random.default_rng(820647219)
    def pair(pool):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist()
            key=tuple(sorted((a,b)))
            if key not in used:
                used.add(key);return a,b
        raise ValueError("insufficient unused roster pairs")
    cohorts=[]
    for u in (0,1):
        group=[]
        for seed in data.SEEDS:
            schedule=np.repeat(league.OPPONENTS,(16,16,16,40,40))
            for j,op in enumerate(rng.permutation(schedule)):
                a,b=pair(train);i=len(group)
                group.append(dict(index=i,update=u,own=a,foe=b,seed=seed,op=str(op),seat=("p1","p2")[(j+seed+u)%2],
                                  sim=1920000000+u*100000+31*i))
        cohorts.append(group)
    prev=data.read(prior.OUT/"inputs.json")["matrix"]
    matrix=[]
    for i in range(128):
        a,b=pair(valid)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prev[2*(i%64)+d],index=i,direction=d,own=own,foe=foe,panel=i//64,sim=1930000000+37*i+d))
    refs=[Path(__file__),OUT/"protocol.md",prior.OUT/"inputs.json",source.OUT/"inputs.json",
          *[archived.modelpath(k,a) for k in data.SEEDS for a in (archived.SEPARATE,archived.JOINT)]]
    league.write_locked(OUT/"inputs.json",dict(training=cohorts,matrix=matrix,training_rosters=len(train),validation_rosters=len(valid),
        hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    print("locked",len(cohorts[0]),"games per learner/update and",len(matrix),"full-game validation fixtures",flush=True)


def rollout_arm(arm,u):return INITIAL if u==0 else arm


def episode_path(arm,u,i):return RUN/"episodes"/rollout_arm(arm,u)/f"{u}-{i}.pkl.gz"


def ends_path(u,i):return RUN/"terminals"/f"{u}-{i}.json"


def parameter_path(arm,seed,u):return OUT/"models"/f"{arm}-{seed}-{u}.json"


@lru_cache(maxsize=32)
def weights(arm,seed,u):
    if u==0:return None
    doc=data.read(parameter_path(arm,seed,u))
    assert (doc["arm"],doc["seed"],doc["update"])==(arm,seed,u)
    return np.array(doc["weights"],np.float32)


def options(seed,view,pairs,ids,z):
    commands=pairs[ids]
    phi=s.ei.mechanics(view,commands).astype(np.float32)
    _,x,start=archived.packet(dict(pairs=commands.numpy(),phi=phi),z)
    model=archived.trained(seed,archived.JOINT)
    score=model.proposal(torch.from_numpy(x),torch.from_numpy(start)).detach().numpy()
    ranked=np.argsort(-score,kind="stable")
    root=set(archived.SUBSETS[ranked[0]])
    one=next(i for i in ranked if len(root.intersection(archived.SUBSETS[i]))==1)
    two=next(i for i in ranked if root.isdisjoint(archived.SUBSETS[i]))
    keys=[ranked[0],one,two]
    x=((x[keys]-model.pcenter.numpy())/model.pscale.numpy()).clip(-4,4)
    hp=lambda roster:sum(p.current_hp_fraction for p in roster if p is not None)/2
    h=hp(view.active_pokemon)-hp(view.opponent_active_pokemon)
    time=min(view.turn,12)/6-1
    diff=x-x[:1]
    features=np.column_stack((diff,diff*h,diff*time,score[keys]-score[keys[0]],np.eye(3)[:,1:])).astype(np.float32)
    assert np.all(features[0]==0)
    return [[ids[j] for j in archived.SUBSETS[k]] for k in keys],features


class Player:
    def __init__(self,seed,arm,u,own,foe,audit,rng=None):
        self.seed,self.arm,self.u,self.rng,self.audit=seed,arm,u,rng,audit
        self.beta=weights(arm,seed,u)
        self.base=archived.prior.fallen.study.policy(seed,archived.BASE,own,foe,audit)

    @torch.no_grad()
    def act(self,m,view,obs,enumerate_moves=False):
        packet={};forced=None
        def propose(seed,raw,v,ordinary,pairs):
            if forced is not None:return packet["offers"][forced]
            original=source.ORIGINAL(seed,raw,v,ordinary,pairs)
            pool=source.pool(seed,raw,v,ordinary,pairs,original)
            if pool is None:return original
            ids,z=pool;offers,x=options(seed,v,pairs,ids,z)
            logits=LOG_PRIOR.copy() if self.beta is None else LOG_PRIOR+x@self.beta
            logp=logits-np.logaddexp.reduce(logits)
            k=int(logp.argmax()) if self.rng is None else int(self.rng.choice(3,p=np.exp(logp).astype(float)/np.exp(logp).astype(float).sum()))
            packet.update(x=x,logp=logp,chosen=k,offers=offers)
            return offers[k]
        state=torch.get_rng_state() if enumerate_moves else None
        with patch.object(s.old,"proposals",propose):
            action=np.asarray(self.base(m,view,obs)).tolist()
            if not packet:return action,None
            self.audit["routed_offers"]=self.audit.get("routed_offers",0)+1
            self.audit["changed_offers"]=self.audit.get("changed_offers",0)+int(packet["chosen"]!=0)
            if enumerate_moves:
                physical=[None]*3
                physical[packet["chosen"]]=action
                for k in range(3):
                    if k==packet["chosen"]:continue
                    forced=k
                    with torch.random.fork_rng(devices=[]):
                        torch.set_rng_state(state)
                        physical[k]=np.asarray(self.base(m,view,obs)).tolist()
                packet["actions"]=physical
        packet.pop("offers")
        return action,packet


def play_episode(job):
    arm,r=job;u=r["update"];dest=episode_path(arm,u,r["index"])
    if dest.exists():return
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    rng=np.random.default_rng(r["sim"]+74651)
    player=Player(r["seed"],arm,u,r["own"],r["foe"],{},rng)
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    frames=[];best=b"";board=None
    while True:
        obs=m.obs();prefix=m.battle.input_log[2:]
        action,record=player.act(m,m.view,data.batch_obs(obs),True)
        if record:
            actions=record["actions"];k=record["chosen"]
            matches=np.array([a==actions[k] for a in actions])
            assert actions[k]==action and matches[k]
            j=len(frames)
            frames.append(dict(x=record["x"],logp=record["logp"],chosen=k,matches=matches,
                               classes=len(set(map(tuple,actions)))))
            key=s.digest("onpolicy-credit-board",u,r["index"],j)
            if not matches.all() and key>best:
                best=key;board=dict(frame=j,digest=data.old.digest(obs),prefix=prefix.copy(),turn=m.battle.turn,actions=actions,
                                    orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in actions])
        done,reward=m.step(action)
        if done:break
    data.save_gzip(dest,dict(fixture=r,frames=frames,board=board,reward=reward,lineup=m.lineup,opp_lineup=m.opponent.lineup))


def branch_one(r):
    u,i=r["update"],r["index"];dest=ends_path(u,i)
    if dest.exists():return
    ep=data.load_gzip(episode_path(BRANCH,u,i));b=ep["board"]
    if b is None:
        league.write_locked(dest,dict(index=i,update=u,games=0,scores=[],digest=None));return
    with patch.object(data.old.probe,"RUN",s.RUN):m=data.old.probe.branch_match()
    m.opponent=s.players()[1];league.league_opponent(m,r["op"],r["own"],r["foe"])
    player=Player(r["seed"],BRANCH,u,r["own"],r["foe"],{})
    results=[];num=0
    for draw in range(3):
        key=s.digest("onpolicy-credit-ending",u,i,b["frame"],draw)
        rng=int.from_bytes(key[8:12],"little")
        outcomes={}
        for a in b["actions"]:
            if tuple(a) in outcomes:continue
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(ep["lineup"],ep["opp_lineup"])
            for t in b["prefix"]:m.battle.step(t["choices"])
            assert m.battle.turn==b["turn"] and data.old.digest(m.obs())==b["digest"]
            m.requests=len(b["prefix"])
            m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
            torch.manual_seed(rng);m.opponent.generator.manual_seed(rng)
            player.rng=np.random.default_rng(rng)
            done,reward=m.step(a)
            while not done:done,reward=m.step(player.act(m,m.view,data.batch_obs(m.obs()))[0])
            outcomes[tuple(a)]=(1+reward)/2;num+=1
        results.append([outcomes[tuple(a)] for a in b["actions"]])
    league.write_locked(dest,dict(index=i,update=u,frame=b["frame"],games=num,scores=results,digest=b["digest"]))


def main(stage,arm,u,jobs):
    if stage=="lock":return lock()
    rows=data.read(OUT/"inputs.json")["training"][u]
    shuffled=np.random.default_rng(314511+u).permutation(len(rows))
    if stage=="rollouts":
        s.old.exp.pool(play_episode,[(arm,rows[i]) for i in shuffled if not episode_path(arm,u,i).exists()],jobs)
        eps=[data.load_gzip(episode_path(arm,u,r["index"])) for r in rows]
        assert all(e["fixture"]==r for r,e in zip(rows,eps,strict=True))
        league.write_locked(OUT/f"trajectories-{rollout_arm(arm,u)}-{u}.json",
            [dict(**e["fixture"],lineup=e["lineup"],opp_lineup=e["opp_lineup"],reward=e["reward"],offers=len(e["frames"]),
                  variable=sum(t["classes"]>1 for t in e["frames"]),board=e["board"] and {k:e["board"][k] for k in ("turn","digest","orders")}) for e in eps])
    else:
        assert arm==BRANCH
        s.old.exp.pool(branch_one,[rows[i] for i in shuffled if not ends_path(u,i).exists()],jobs)
        records=[data.read(ends_path(u,r["index"])) for r in rows]
        league.write_locked(OUT/f"counterfactuals-{u}.json",records)
        print(sum(r["games"] for r in records),"native terminal games",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","rollouts","branches"))
    p.add_argument("--arm",choices=(PG,BRANCH),default=BRANCH);p.add_argument("--update",type=int,choices=(0,1),default=0);p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True);main(a.stage,a.arm,a.update,a.jobs)

