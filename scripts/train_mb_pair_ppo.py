"""Matched 16k/65k league PPO updates, with deterministic resumable rollout shards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import pickle

import numpy as np
import torch

from mb_pair_policy import Actor, ARMS, BLOCK, OUT, RUN, SEEDS, TEMPERATURE, checkpoint, frame, load, probabilities
import mb_benchmark_league as league
from mb_rollout_branches import pairing
from vgc_posttrain import Match

SHARDS=64
HORIZON=BLOCK//SHARDS

def init():
    from mb_pair_forecast_compat import install
    install()
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass

@functools.lru_cache(maxsize=2)
def behavior(seed,arm,u):
    return load(seed,arm,u).requires_grad_(False)

def rollout_path(seed,arm,u,k):
    # Both initial actors implement the parent exactly; both fit on the same first batch.
    tag="shared" if u==0 else arm
    return RUN/"rollouts"/f"{tag}-{seed}"/f"{u}-{k}.pkl.gz"

@functools.lru_cache()
def protected():
    dev=json.loads((league.v1.OUT/"development.json").read_text())
    reserve=json.loads((league.v1.OUT/"rosters.json").read_text())
    paths=dev["a"]+dev["b"]+reserve["test_a"]+reserve["test_b"]
    return {Path(p).stem for p in paths},{league.v1.filehash(league.ROOT/p) for p in paths}

@functools.lru_cache(maxsize=128)
def train_roster(path):
    ids,hashes=protected()
    assert Path(path).stem not in ids and league.v1.filehash(league.ROOT/path) not in hashes
    return path

def setup(seed,u,k,episode):
    # One arm's game length cannot change its peer's opponent, team list, or seed stream.
    index=((u*SHARDS+k)*HORIZON+episode)
    own,foe,side=pairing(seed,32000+index)
    if (u+k+episode)%2:own,foe=foe,own
    op=league.OPPONENTS[(u+k)%5]
    sim=1_165_000_000+(seed-2)*400_000+index
    return train_roster(own),train_roster(foe),side,op,sim

def serial(frame):
    obs,ids,bias,semantic=frame
    return obs,ids.numpy().astype(np.int16),bias.numpy(),semantic

def decode(frame):
    obs,ids,bias,semantic=frame
    return obs,torch.from_numpy(ids).long(),torch.from_numpy(bias),semantic

@torch.no_grad()
def collect(task):
    seed,arm,u,k=task
    path=rollout_path(seed,arm,u,k)
    if path.exists():return
    model=behavior(seed,arm,u)
    frames=[]; actions=[]; logs=[]; values=[]; rewards=[]; ends=[]; episodes=[]
    done=True
    while len(frames)<HORIZON:
        if done:
            own,foe,side,op,sim=setup(seed,u,k,len(episodes))
            match=Match()
            league.league_opponent(match,op,own,foe)
            match.reset(own,foe,sim,side,preview="native")
            rng=torch.Generator().manual_seed(sim+411_000_000)
            episodes.append(dict(own=Path(own).stem,foe=Path(foe).stem,seat=side,op=op,sim=sim,
                                 start=len(frames),lineup=match.lineup,opp_lineup=match.opponent.lineup))
        f=frame(model,match.obs(),match.view,seed)
        dist,v,ids=probabilities(model,[f])
        idx=torch.multinomial(dist.probs[0],1,generator=rng)
        frames.append(serial(f)); actions.append(int(idx)); logs.append(float(dist.log_prob(idx))); values.append(float(v))
        done,reward=match.step(ids[0,idx.item()].tolist())
        rewards.append(float(reward) if done else 0.)
        ends.append(done)
        if done:episodes[-1]["terminal"]=reward
    bootstrap=0.
    if not done:
        _,v,_=probabilities(model,[frame(model,match.obs(),match.view,seed)])
        bootstrap=float(v)
    adv=np.empty(HORIZON,dtype=np.float32)
    carry=0.
    for j in reversed(range(HORIZON)):
        nextv=bootstrap if j==HORIZON-1 else values[j+1]
        keep=float(not ends[j])
        carry=rewards[j]+keep*nextv-values[j]+keep*.95*carry
        adv[j]=carry
    record=dict(frames=frames,actions=actions,old=logs,adv=adv,returns=adv+np.asarray(values,np.float32),
                opponent=op,episodes=episodes)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as out:pickle.dump(record,out,protocol=5)
    tmp.replace(path)

def optimizer(model):
    enc=[]
    for e in (model.backbone.base.pi_features_extractor,model.backbone.base.vf_features_extractor):
        enc.extend(e.pokemon_encoder.layers[-1].parameters())
    enc_ids={id(p) for p in enc}
    heads=[p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    return torch.optim.Adam([{"params":enc,"lr":3e-5},{"params":heads,"lr":1e-4}],eps=1e-5)

def fit(task):
    seed,arm,u=task
    dest=checkpoint(seed,arm,u+1)
    if dest.exists():return
    model=load(seed,arm,u)
    opt=optimizer(model)
    if u:opt.load_state_dict(torch.load(checkpoint(seed,arm,u),map_location="cpu",weights_only=True)["optimizer"])
    mix=json.loads((league.OUT/"weights.json").read_text())["weights"]
    frames=[]; actions=[]; old=[]; adv=[]; targets=[]; opponents=[]; fixtures=[]
    for k in range(SHARDS):
        with gzip.open(rollout_path(seed,arm,u,k),"rb") as inp:r=pickle.load(inp)
        frames.extend(decode(f) for f in r["frames"])
        actions.extend(r["actions"]);old.extend(r["old"]);adv.extend(r["adv"]);targets.extend(r["returns"])
        opponents.extend([r["opponent"]]*HORIZON)
        fixtures.extend(r["episodes"])
    assert len(frames)==BLOCK
    a=torch.tensor(actions); old=torch.tensor(old); adv=torch.tensor(np.array(adv),dtype=torch.float32)
    y=torch.tensor(np.array(targets),dtype=torch.float32)
    counts={op:opponents.count(op) for op in league.OPPONENTS}
    w=torch.tensor([mix[op]*BLOCK/counts[op] for op in opponents],dtype=torch.float32)
    adv=adv-(adv*w).mean()
    adv=adv/((w*adv.square()).mean().sqrt()+1e-8)
    with torch.no_grad():
        for ix in torch.arange(BLOCK).split(32):
            dist,_,_=probabilities(model,[frames[i] for i in ix.tolist()])
            torch.testing.assert_close(dist.log_prob(a[ix]),old[ix],atol=.0003,rtol=.0001)
    gen=torch.Generator().manual_seed(12199+u*17+seed)
    ratios=[]; approx_kl=[]
    for _ in range(2):
        for ix in torch.randperm(BLOCK,generator=gen).split(32):
            dist,v,_=probabilities(model,[frames[i] for i in ix.tolist()])
            log_ratio=dist.log_prob(a[ix])-old[ix]
            ratio=log_ratio.exp()
            pg=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            loss=(w[ix]*(-pg+.5*(v-y[ix]).square()-.002*dist.entropy())).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.5,error_if_nonfinite=True)
            opt.step()
            ratios.extend(ratio.detach().tolist())
            approx_kl.extend((ratio.detach()-1-log_ratio.detach()).tolist())
    metrics=dict(seed=seed,arm=arm,update=u+1,steps=(u+1)*BLOCK,opponent_decisions=counts,
                 episodes=len(fixtures),complete=sum("terminal" in r for r in fixtures),
                 wins=sum(r.get("terminal")==1 for r in fixtures),clip_fraction=float(np.mean(np.abs(np.array(ratios)-1)>.2)),
                 approx_kl=float(np.mean(approx_kl)),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(seed=seed,arm=arm,update=u+1,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
    league.v1.save(OUT/"training"/f"{arm}-{seed}-{u+1}.json",dict(**metrics,fixtures=fixtures))
    tmp.replace(dest)
    print("fit",arm,seed,(u+1)*BLOCK,"decisions",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=72)
    ap.add_argument("--steps",type=int,choices=(16384,65536),default=16384)
    args=ap.parse_args()
    init()
    RUN.mkdir(parents=True,exist_ok=True)
    league.write_locked(OUT/"inputs.json",dict(
        seed_list=SEEDS,shards=SHARDS,horizon=HORIZON,block=BLOCK,temperature=TEMPERATURE,
        weights=league.v1.filehash(league.OUT/"weights.json"),league=league.v1.filehash(league.OUT/"protocol.json"),
        parent={s:league.v1.filehash(league.ROOT/f"runs/sketch5-mb-expert-iteration/round-2/policy-{s}.pt") for s in SEEDS},
        code={name:league.v1.filehash(league.ROOT/"scripts"/name) for name in ("mb_pair_policy.py","train_mb_pair_ppo.py","mb_pair_forecast_compat.py")},
        protocol=league.v1.filehash(OUT/"protocol.md")))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for u in range(args.steps//BLOCK):
            active=[(s,a,u) for s in SEEDS for a in ARMS if not checkpoint(s,a,u+1).exists()]
            if not active:continue
            need={(s,"pair" if u==0 else a,u,k) for s,a,_ in active for k in range(SHARDS)
                  if not rollout_path(s,a,u,k).exists()}
            tasks=sorted(need,key=lambda t:(-((t[2]+t[3])%5),t[3],t[0],t[1]))
            list(pool.map(collect,tasks))
            list(pool.map(fit,active))
            print("completed both arms",SEEDS,(u+1)*BLOCK,flush=True)

if __name__=="__main__":main()

