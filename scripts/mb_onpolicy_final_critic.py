"""Train a PPO policy on the joint orders it executes in full searched games."""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mb_slot_symmetric_ppo as symmetry
import train_mb_competitive_final_ppo as previous

s, data, league = previous.s, previous.data, previous.league
NAME = "sketch5-mb-onpolicy-final-critic"
RUN, OUT = data.ROOT/"runs"/NAME, data.ROOT/"results"/NAME
BASE = symmetry.ALL
ARMS = ("detachedfinalcritic", "sharedfinalcritic")
UPDATES = 3
TEMPERATURE = previous.TEMPERATURE
NATIVE_PLAN = s.CUSTOM


def lock():
    prior = data.read(s.OUT/"inputs.json")
    router = data.read(data.ROOT/"results/sketch5-mb-matchup-ppo-router/inputs.json")
    pools = [prior["training_teams"], prior["validation_teams"]]
    dev = data.read(league.v1.OUT/"development.json")
    reserve = data.read(league.v1.OUT/"rosters.json")
    hashes = [{league.v1.filehash(data.ROOT/t) for t in teams} for teams in
              [*pools, dev["a"]+dev["b"], reserve["test_a"]+reserve["test_b"]]]
    assert all(hashes[i].isdisjoint(hashes[j]) for i in range(4) for j in range(i))
    seen = {tuple(sorted((r["own"],r["foe"]))) for group in
            (prior["cases"], prior["matrix"], router["training"], data.fixture_bank(), s.old.base.matrix(),
             s.prior.fresh_matrix(), s.old.matrix(), data.read(s.prior.risk.OUT/"inputs.json")["matrix"]) for r in group}
    rng = np.random.default_rng(21938817)
    def next_pair(pool):
        for _ in range(100000):
            a,b = rng.choice(pool,2,replace=False).tolist()
            key = tuple(sorted((a,b)))
            if key not in seen:
                seen.add(key)
                return a,b
        raise ValueError("insufficient unique pairings")
    training = []
    for u in range(UPDATES):
        for seed in data.SEEDS:
            for op,count in zip(league.OPPONENTS,(8,8,8,20,20),strict=True):
                for _ in range(count//2):
                    a,b = next_pair(pools[0])
                    for direction,(own,foe) in enumerate(((a,b),(b,a))):
                        i=len(training)
                        training.append(dict(index=i,direction=direction,own=own,foe=foe,op=op,update=u,
                            seed=seed,seat=("p1","p2")[(i//2+direction)%2],sim=1695010000+37*i))
    matrix=[]
    for i in range(len(prior["matrix"])//2):
        a,b=next_pair(pools[1])
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prior["matrix"][2*i+d],own=own,foe=foe,sim=1699810000+37*i+d))
    files=[Path(__file__),OUT/"protocol.md",Path(previous.__file__),Path(symmetry.__file__),symmetry.OUT/"verified.json",
           s.OUT/"inputs.json",league.OUT/"weights.json",data.ROOT/"scripts/eval_mb_onpolicy_final_critic.py"]
    inputs=dict(training=training,matrix=matrix,seeds=list(data.SEEDS),
        hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    if (OUT/"inputs.json").exists():
        orig=data.read(OUT/"inputs.json")
        assert all(inputs[k]==orig[k] for k in ("training","matrix","seeds"))
        for p in files:
            key=str(p.relative_to(data.ROOT))
            if key not in ("scripts/mb_onpolicy_final_critic.py","scripts/eval_mb_onpolicy_final_critic.py"):
                assert inputs["hashes"][key]==orig["hashes"][key]
    else:
        league.write_locked(OUT/"inputs.json",inputs)
    league.write_locked(OUT/"native-order-lock.json",inputs)
    print("training fixtures",len(training),"selection fixtures",len(matrix),flush=True)


class JointActorCritic(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.core=s.actor.load(seed,s.original.fit.TARGET,s.actor.UPDATES)
        self.public=nn.Linear(10,1,bias=False)
        self.critic=nn.Linear(self.core.encoder.pokemon_proj.out_features,1)
        nn.init.zeros_(self.public.weight)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.eval()

    def forward(self,batch,shared):
        frames=[x["frame"] for x in batch]
        def tensor(rows,key):
            return torch.from_numpy(np.stack([f[key] for f in rows]))
        obs=tensor(frames,"obs")
        features=tensor(batch,"public")
        pairs=tensor(frames,"pairs").long()
        mechanics=tensor(frames,"phi")
        h=s.actor.ctx.contextual(self.core.encoder,obs)
        raw=tensor(frames,"base")+s.actor.ctx.BETA*self.core.head(h,obs,pairs,mechanics,self.core.encoder)
        change=raw-tensor(batch,"frozen")
        scores=tensor(batch,"start")+change-change[:,:1]+self.public(5*(features-features[:,:1])).squeeze(-1)
        pooled=h[:,0] if shared else h[:,0].detach()
        anchor=(tensor(batch,"start").softmax(1)*features[:,:,3]).sum(1).clamp(.01,.99)
        value=(anchor.logit()+self.critic(pooled).flatten()).sigmoid()
        return scores.log_softmax(1),value


def ckpt(seed,arm,u):
    return RUN/"models"/arm/f"{seed}-{u}.pt"


def model(seed,arm,u):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(343175+seed)
        m=JointActorCritic(seed)
    if u:
        p=torch.load(ckpt(seed,arm,u),map_location="cpu",weights_only=True)
        assert (p["seed"],p["arm"],p["update"])==(seed,arm,u)
        m.load_state_dict(p["state"])
    return m


@lru_cache(maxsize=12)
def frozen(seed,arm,u):
    return model(seed,arm,u).requires_grad_(False)


def policy(seed,arm,u,own,foe,audit,generator=None,records=None):
    ref=symmetry.policy(seed,BASE,own,foe,audit)
    if arm==BASE:
        return ref
    net=frozen(seed,arm,u)
    @torch.no_grad()
    def choose(m,view,raw):
        def execute(*args):
            # The symmetric player sets up its physical candidates before calling this hook.
            with patch.object(s,"CUSTOM",NATIVE_PLAN):
                result,b=s.inspect_plan(args)
            if b is None:
                return result
            f=s.actor.frame(seed,{k:v[0].numpy() for k,v in raw.items()},view,only=b["actions"])
            example=previous.prepare(seed,f,b["public"],b["win"])
            lp,val=net([example],arm==ARMS[1])
            lp=lp[0]
            if not u:
                np.testing.assert_allclose(lp.numpy(),torch.from_numpy(example["start"]).log_softmax(0).numpy(),atol=2e-5,rtol=1e-5)
                assert b["actions"][0]==result["action"]
            chosen=int(lp.argmax()) if generator is None else int(torch.multinomial(lp.exp(),1,generator=generator))
            audit["eligible"]=audit.get("eligible",0)+1
            audit["changed"]=audit.get("changed",0)+int(chosen!=0)
            if records is not None:
                records.append(dict(example=example,action=chosen,lp=float(lp[chosen]),value=float(val[0])))
            return dict(result,action=b["actions"][chosen])
        with patch.object(s,"CUSTOM",execute):
            return ref(m,view,raw)
    return choose


def episode_path(r,arm):
    group="initial" if not r["update"] else arm
    return RUN/"native-episodes"/group/f"{r['index']}.pkl.gz"


def collect(task):
    r,arm=task
    dest=episode_path(r,arm)
    if dest.exists():return
    episodes=[]
    audit={}
    generator=torch.Generator().manual_seed(r["sim"]+210000)
    choose=policy(r["seed"],arm,r["update"],r["own"],r["foe"],audit,generator,episodes)
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    for _ in range(600):
        done,reward=m.step(choose(m,m.view,data.batch_obs(m.obs())))
        if done:break
    assert done and reward in (-1,0,1)
    data.save_gzip(dest,dict(fixture=r,score=(1+reward)/2,rows=episodes,audit=audit,lineup=m.lineup,opp_lineup=m.opponent.lineup))


def collect_round(u,jobs):
    rows=[r for r in data.read(OUT/"inputs.json")["training"] if r["update"]==u]
    tasks=[(r,a) for r in rows for a in (ARMS if u else ARMS[:1]) if not episode_path(r,a).exists()]
    rng=np.random.default_rng(37451+u)
    s.old.exp.pool(collect,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def fit(task):
    u,seed,arm=task
    record=OUT/"updates"/f"{arm}-{seed}-{u+1}.json"
    dest=ckpt(seed,arm,u+1)
    if record.exists():
        assert data.read(record)["sha256"]==league.v1.filehash(dest)
        return
    fixtures=[r for r in data.read(OUT/"inputs.json")["training"] if (r["seed"],r["update"])==(seed,u)]
    assert len(fixtures)==64
    net=model(seed,arm,u)
    shared=arm==ARMS[1]
    rows=[]
    weights=[]
    advantage=[]
    episodes=[]
    league_weights=data.read(league.OUT/"weights.json")["weights"]
    for r in fixtures:
        packet=data.load_gzip(episode_path(r,arm))
        assert packet["fixture"]==r
        samples=packet["rows"]
        terminal=packet["score"]
        episodes.append(dict(**r,lineup=packet["lineup"],opp_lineup=packet["opp_lineup"],score=terminal,decisions=len(samples)))
        # Undiscounted at decision times; transitions with delegated actions carry through to the next choice we control.
        carry=0.
        local=[]
        for j in reversed(range(len(samples))):
            next_value=terminal if j+1==len(samples) else samples[j+1]["value"]
            carry=next_value-samples[j]["value"]+.95*carry
            local.append(carry)
        advantage.extend(reversed(local))
        rows.extend(samples)
        weights.extend([league_weights[r["op"]]/sum(x["op"]==r["op"] for x in fixtures)]*len(samples))
    assert len(rows)>16
    x=[v["example"] for v in rows]
    a=torch.tensor([v["action"] for v in rows])
    old=torch.tensor([v["lp"] for v in rows])
    v0=torch.tensor([v["value"] for v in rows])
    adv=torch.tensor(advantage,dtype=torch.float32)
    target=adv+v0
    w=torch.tensor(weights,dtype=torch.float32)
    w/=w.mean()
    center=(w*adv).mean()
    adv=(adv-center)/(w*(adv-center).square()).mean().sqrt().clamp_min(.03)
    ref=torch.from_numpy(np.stack([f["start"] for f in x])).log_softmax(1)
    ids=torch.arange(len(rows))
    def get(ix):
        return net([x[int(i)] for i in ix],shared)
    def all_values():
        out=[get(ix) for ix in ids.split(24)]
        return tuple(torch.cat(a) for a in zip(*out,strict=True))
    with torch.no_grad():
        pre,v=all_values()
        torch.testing.assert_close(pre[ids,a],old,atol=6e-5,rtol=1e-5)
        torch.testing.assert_close(v,v0,atol=1e-5,rtol=1e-5)
    optimizer=torch.optim.AdamW([{"params":net.core.encoder.pokemon_encoder.layers[-1].parameters(),"lr":2e-5},
        {"params":net.core.head.parameters(),"lr":1e-4},{"params":net.public.parameters(),"lr":.003},
        {"params":net.critic.parameters(),"lr":.001}],eps=1e-5,weight_decay=.001)
    rng=torch.Generator().manual_seed(285742+77*u+seed)
    for epoch in range(3):
        for ix in ids[torch.randperm(len(rows),generator=rng)].split(32):
            p,v=get(ix)
            ratio=(p[torch.arange(len(ix)),a[ix]]-old[ix]).exp()
            clip=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            kld=(p.exp()*(p-ref[ix])).sum(1)
            loss=(w[ix]*(-clip+.5*(v-target[ix]).square()+.08*kld)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        p,v=all_values()
        stats=dict(kl=float((pre.exp()*(pre-p)).sum(1).mean()),entropy=float(-(p.exp()*p).sum(1).mean()),
             changed=int((p.argmax(1)!=0).sum()),decisions=len(rows),reward=float(np.mean([e["score"] for e in episodes])),
             critic_pre=float((v0-target).square().mean()),critic_post=float((v-target).square().mean()))
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(seed=seed,arm=arm,update=u+1,state=net.state_dict()),tmp)
    tmp.replace(dest)
    league.write_locked(record,dict(stats=stats,episodes=episodes,sha256=league.v1.filehash(dest)))
    print(arm,seed,u+1,stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","collect","fit"))
    p.add_argument("--update",type=int,choices=range(UPDATES),default=0)
    p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.stage=="lock":lock()
    elif args.stage=="collect":collect_round(args.update,args.jobs)
    else:s.old.exp.pool(fit,[(args.update,seed,a) for seed in data.SEEDS for a in ARMS],args.jobs)

