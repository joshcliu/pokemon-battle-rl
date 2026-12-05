"""On-policy PPO for the deployed planner, using frozen per-action search values."""
import argparse
import functools
import gzip
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

import mb_benchmark_league as league
import mb_expert_iteration as ei
import mb_pair_policy as parent
import train_mb_pair_ppo as base
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-search-policy-ppo"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
HORIZON=32
SHARDS=64
BLOCK=HORIZON*SHARDS
TEMPERATURE=1.25

def checkpoint(seed,update):
    return RUN/"models"/f"seed-{seed}"/f"update-{update}.pt"

def actor(seed,update):
    model=parent.Actor(seed,"pair")
    if update:
        state=torch.load(checkpoint(seed,update),map_location="cpu",weights_only=True)
        assert (state["seed"],state["update"])==(seed,update)
        model.load_state_dict(state["model"])
    return model

@functools.lru_cache(maxsize=3)
def behavior(seed,u):
    return actor(seed,u).requires_grad_(False)

@functools.lru_cache(maxsize=1)
def rosters():
    spec=json.loads((OUT/"teams.json").read_text())
    for f,h in spec["sha256"].items():assert league.v1.filehash(league.ROOT/f)==h
    return spec["rosters"]

def fixture(seed,u,k,n):
    ix=(u*SHARDS+k)*HORIZON+n
    rng=np.random.default_rng([74139,seed,ix])
    a,b=rng.choice(rosters(),2,replace=False).tolist()
    return a,b,("p1","p2")[(ix+k+seed)%2],league.OPPONENTS[(u+k)%5],1_761_000_000+(seed-2)*500000+ix

def shard(seed,u,k):
    return RUN/"rollouts"/f"seed-{seed}"/f"{u}-{k}.pkl.gz"

def evaluate_frames(model,frames,choices,values,baseline):
    priors,critic,_=parent.probabilities(model,frames,temperature=1.)
    ids=pad_sequence([torch.as_tensor(x,dtype=torch.long) for x in choices],batch_first=True)
    q=pad_sequence([torch.as_tensor(x,dtype=torch.float32) for x in values],batch_first=True,padding_value=-torch.inf)
    logits=priors.logits.gather(1,ids)+40*q
    search=torch.as_tensor(baseline,dtype=critic.dtype)
    combined=torch.where(search.isfinite(),.5*critic+.5*search.nan_to_num(),critic)
    return Categorical(logits=logits/TEMPERATURE),combined

@torch.no_grad()
def search_step(model,match,seed,prior):
    raw=match.obs()
    f=parent.frame(model,raw,match.view,seed)
    pairs,logp=parent.adjusted(model,batch_obs(raw),match.view,seed)
    assert torch.equal(pairs,f[1])
    with patch.object(ei,"distribution",lambda *_:(pairs,logp)),patch.object(ei,"engine",lambda:league.backend("heuristic","candidate")):
        res=ei.plan(model.backbone,batch_obs(raw),match.view,seed,prior,ei.leaf_value(seed,2))
    if res["ids"] is None:
        choices=np.arange(len(pairs))
        q=np.zeros(len(pairs),np.float32)
        mean=np.nan
    else:
        choices=np.asarray(res["ids"])
        actual=np.asarray(res["values"],dtype=np.float32)
        q=actual-actual.max()
        mean=2*float(actual.max())-1
    dist,v=evaluate_frames(model,[f],[choices],[q],[mean])
    greedy=pairs[choices[int(dist.logits[0].argmax())]].tolist()
    if greedy!=res["action"]:
        # Exact ties can be broken differently by NumPy and torch. Enforce equivalence in score.
        wanted=np.flatnonzero((pairs[choices].numpy()==res["action"]).all(1))
        assert len(wanted)==1 and float(dist.logits.max()-dist.logits[0,int(wanted[0])])<.0001
    return f,choices,q,mean,dist,float(v)

@torch.no_grad()
def collect(task):
    seed,u,k=task
    dest=shard(seed,u,k)
    if dest.exists():return
    model=behavior(seed,u)
    fs=[];choices=[];qs=[];means=[];actions=[];old=[];values=[];rewards=[];ends=[];episodes=[]
    done=True
    while len(fs)<HORIZON:
        if done:
            own,foe,side,op,sim=fixture(seed,u,k,len(episodes))
            _,prior=ei.public_info(own,foe,seed)
            match=Match()
            league.league_opponent(match,op,own,foe)
            match.reset(own,foe,sim,side,preview="native")
            rng=torch.Generator().manual_seed(sim+12700000)
            episodes.append(dict(own=Path(own).stem,foe=Path(foe).stem,op=op,side=side,sim=sim,
                            lineup=match.lineup,opp_lineup=match.opponent.lineup,start=len(fs)))
        f,ids,q,mean,dist,v=search_step(model,match,seed,prior)
        a=torch.multinomial(dist.probs[0],1,generator=rng)
        fs.append(base.serial(f)); choices.append(ids);qs.append(q);means.append(mean)
        actions.append(int(a));old.append(float(dist.log_prob(a)));values.append(v)
        done,r=match.step(f[1][ids[int(a)]].tolist())
        rewards.append(float(r) if done else 0.);ends.append(done)
        if done:episodes[-1]["terminal"]=r
    carry=0.
    nextv=0. if done else search_step(model,match,seed,prior)[-1]
    adv=np.empty(HORIZON,dtype=np.float32)
    for j in reversed(range(HORIZON)):
        keep=1.-float(ends[j])
        carry=rewards[j]+keep*nextv-values[j]+.95*keep*carry
        adv[j]=carry;nextv=values[j]
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as stream:
        pickle.dump(dict(fs=fs,choices=choices,q=qs,means=means,a=actions,old=old,adv=adv,
                    returns=adv+np.asarray(values,np.float32),episodes=episodes),stream,protocol=5)
    tmp.replace(dest)

def fit(task):
    seed,u=task
    dest=checkpoint(seed,u+1)
    if dest.exists():return
    model=actor(seed,u)
    opt=base.optimizer(model)
    if u:opt.load_state_dict(torch.load(checkpoint(seed,u),map_location="cpu",weights_only=True)["optimizer"])
    records=[]
    for k in range(SHARDS):
        with gzip.open(shard(seed,u,k),"rb") as stream:records.append(pickle.load(stream))
    def stack(key):return [x for r in records for x in r[key]]
    frames=[base.decode(f) for f in stack("fs")]
    choices,q,means=map(stack,("choices","q","means"))
    actions=torch.tensor(stack("a"));old=torch.tensor(stack("old"))
    adv=torch.as_tensor(np.asarray(stack("adv")));returns=torch.as_tensor(np.asarray(stack("returns")))
    opponents=[r["episodes"][0]["op"] for r in records for _ in range(HORIZON)]
    mix=json.loads((league.OUT/"weights.json").read_text())["weights"]
    w=torch.tensor([mix[op]*BLOCK/opponents.count(op) for op in opponents],dtype=torch.float32)
    adv=adv-(adv*w).mean();adv=adv/((w*adv.square()).mean().sqrt()+1.e-8)
    def batch(idx):
        ix=idx.tolist()
        return evaluate_frames(model,[frames[i] for i in ix],[choices[i] for i in ix],[q[i] for i in ix],[means[i] for i in ix])
    with torch.no_grad():
        for ix in torch.arange(BLOCK).split(32):
            dist,_=batch(ix)
            torch.testing.assert_close(dist.log_prob(actions[ix]),old[ix],atol=.0003,rtol=.0001)
    gen=torch.Generator().manual_seed(4982+seed+u*73)
    kl=[]
    for _ in range(2):
        for ix in torch.randperm(BLOCK,generator=gen).split(32):
            dist,v=batch(ix);diff=dist.log_prob(actions[ix])-old[ix];ratio=diff.exp()
            pg=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            loss=(w[ix]*(-pg+.5*(v-returns[ix]).square()-.002*dist.entropy())).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            kl.append(float((ratio.detach()-1-diff.detach()).mean()))
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(seed=seed,update=u+1,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
    league.v1.save(OUT/"updates"/f"{seed}-{u+1}.json",dict(seed=seed,steps=(u+1)*BLOCK,
            searched=sum(np.isfinite(float(v)).item() for v in means),kl=float(np.mean(kl)),episodes=stack("episodes")))
    tmp.replace(dest);print("fit",seed,(u+1)*BLOCK,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=36)
    ap.add_argument("--steps",type=int,choices=(4096,16384,65536),default=16384)
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args();base.init()
    league.write_locked(OUT/"inputs.json",dict(protocol=league.v1.filehash(OUT/"protocol.md"),teams=league.v1.filehash(OUT/"teams.json"),
                 source=league.v1.filehash(Path(__file__)),score=league.v1.filehash(league.OUT/"weights.json")))
    if args.smoke:
        for k in (0,4):collect((2,0,k))
        return
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=base.init) as pool:
        for u in range(args.steps//BLOCK):
            seeds=[s for s in parent.SEEDS if not checkpoint(s,u+1).exists()]
            todo=[(s,u,k) for k in range(SHARDS) for s in seeds if not shard(s,u,k).exists()]
            todo.sort(key=lambda t:(-((u+t[2])%5),t[2],t[0]))
            list(pool.map(collect,todo));list(pool.map(fit,[(s,u) for s in seeds]))
            print("all seeds",(u+1)*BLOCK,flush=True)

if __name__=="__main__":main()

