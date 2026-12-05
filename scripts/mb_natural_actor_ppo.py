"""Training data, proposal actor, and matched on-policy battle collection."""
import argparse
import copy
import functools
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.distributions import Categorical

import train_mb_natural_breadth as breadth
import mb_pair_forecast_compat as compat
from mb_continuation_ablation import Hybrid

study, data, league = breadth.study, breadth.data, breadth.league
ctx, ei = data.context, data.context.ei
NAME = "sketch5-mb-natural-actor-ppo"
RUN, OUT = data.ROOT/"runs"/NAME, data.ROOT/"results"/NAME
ARMS = ("terminalbudgetppo","pairedreturnppo","terminalshortppo")
UPDATES, CORE, SHARD = 4, 32, 4
TEMP = .75


def init():
    study.cross.compatibility.study.RUN = RUN
    study.cross.compatibility.init()
    original = Hybrid.call
    def checked(service, packet):
        try:
            return original(service, packet)
        except RuntimeError as exc:
            msg = str(exc)
            if "actions" not in packet or "Continuation rejected:" not in msg or "You sent more choices than unfainted Pokémon" not in msg:
                raise
            with (RUN/"training-hypothetical.jsonl").open("a") as stream:
                stream.write(json.dumps({"pid":os.getpid(),"error":msg.splitlines()[0]})+"\n")
            raise compat.UnknownDummy("undefined speculative orders for the remaining live slots") from exc
    Hybrid.call = checked


@functools.lru_cache(maxsize=1)
def manifest():
    return data.read(OUT/"inputs.json")


def make_manifest():
    bank = data.read(breadth.OUT/"inputs.json")["training"]
    fixtures = data.fixture_bank()
    held = {r[k] for r in fixtures if r["validation"] for k in ("own","foe")}
    development = data.read(league.v1.OUT/"development.json")
    reserve = data.read(league.v1.OUT/"rosters.json")
    protected = set(development["a"]+development["b"]+reserve["test_a"]+reserve["test_b"]) | held
    protected_hashes = {league.v1.filehash(data.ROOT/p) for p in protected}
    available = [r for r in fixtures if not r["validation"]]
    source = {r["index"]:r for r in available}
    rounds = {}
    for s in data.SEEDS:
        labels = sorted(bank[str(s)]["naturalwide"],key=lambda q:breadth.rank("ppo blocks",s,q["index"],q["key"]))
        assert len(labels)==152
        schedule=[]
        for u in range(UPDATES):
            used=labels[38*u:38*(u+1)]
            core=[]
            for op,quota in zip(league.OPPONENTS,(4,4,4,10,10),strict=True):
                rows=sorted((r for r in available if r["op"]==op),key=lambda r:breadth.rank("from preview",s,u,r["index"]))
                core.extend(rows[:quota])
            extra=[source[r["index"]] for r in used for _ in range(8)]
            games=[]
            for n,r in enumerate(core+extra):
                games.append(dict(own=r["own"],foe=r["foe"],op=r["op"],seat=r["seat"],fixture=r["index"],number=n,
                                  sim=1513000000+100000*(s-2)+1000*u+n))
            schedule.append(dict(roots=used,games=games))
        rounds[str(s)]=schedule
    roster={r[k] for schedule in rounds.values() for u in schedule for r in u["games"] for k in ("own","foe")}
    assert roster.isdisjoint(protected) and all(league.v1.filehash(data.ROOT/p) not in protected_hashes for p in roster)
    files=[Path(__file__),OUT/"protocol.md",data.ROOT/"scripts/train_mb_natural_actor_ppo.py",
           data.ROOT/"scripts/eval_mb_natural_actor_ppo.py",breadth.OUT/"inputs.json",breadth.base.source.OUT/"natural.json",
           league.OUT/"weights.json",*[study.cross.incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(seeds=list(data.SEEDS),rounds=rounds,training_rosters=sorted(roster),
        files={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))
    print("locked",len(roster),"training rosters and",CORE+304,"games per matched update",flush=True)


class Proposal(nn.Module):
    def __init__(self,seed):
        super().__init__()
        head,extractor=ctx.trained(seed)
        self.head=copy.deepcopy(head).requires_grad_(True)
        self.encoder=copy.deepcopy(extractor).requires_grad_(False)
        self.encoder.pokemon_encoder.layers[-1].requires_grad_(True)
        self.value=nn.Linear(self.encoder.pokemon_proj.out_features,1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        self.eval()

    def forward(self,frames):
        # Raw observations are public. Cached base logits already include the frozen mechanics prior.
        raw=torch.from_numpy(np.stack([f["obs"] for f in frames]))
        ids=pad_sequence([torch.as_tensor(f["pairs"],dtype=torch.long) for f in frames],batch_first=True)
        phi=pad_sequence([torch.as_tensor(f["phi"]) for f in frames],batch_first=True)
        base=pad_sequence([torch.as_tensor(f["base"]) for f in frames],batch_first=True,padding_value=-torch.inf)
        h=ctx.contextual(self.encoder,raw)
        logits=base+ctx.BETA*self.head(h,raw,ids,phi,self.encoder)
        return logits,self.value(h[:,0].detach()).flatten()


def ckpt(seed,arm,u):
    return RUN/"models"/arm/f"{seed}-{u}.pt"


def load(seed,arm,u):
    model=Proposal(seed)
    if u:
        r=torch.load(ckpt(seed,arm,u),map_location="cpu",weights_only=True)
        assert (r["seed"],r["arm"],r["update"])==(seed,arm,u)
        model.load_state_dict(r["model"])
    return model


@functools.lru_cache(maxsize=4)
def frozen(seed,arm,u):
    return load(seed,arm,u).eval().requires_grad_(False)


@torch.no_grad()
def frame(seed,raw,view,only=None):
    ids,lp=ctx.parent.ARCHIVED_DISTRIBUTION(ei.policy(seed,2),data.batch_obs(raw))
    if only is not None:
        lookup={tuple(a):j for j,a in enumerate(ids.tolist())}
        pick=[lookup[tuple(a)] for a in only]
        ids,lp=ids[pick],lp[pick]
    mechanics=ei.mechanics(view,ids)
    combined=np.asarray(lp.numpy()+mechanics@ei.fitted(seed),np.float32)
    return dict(obs=raw["observation"].copy(),pairs=ids.numpy().astype(np.int16),phi=mechanics.astype(np.float32),base=combined)


def rootfile(i):
    return RUN/"observations"/f"{i}.pkl.gz"


@torch.no_grad()
def reconstruct(i):
    if rootfile(i).exists():return
    r=study.root(i)
    m=data.Match(independent=True)
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    cases={}
    try:
        for key,b in r["boards"].items():
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for step in b["prefix"]:m.battle.step(step["choices"])
            assert study.cross.replay.observation(m)==b["digest"]
            cases[key]={s:frame(s,m.obs(),m.view,b["actions"]) for s in data.SEEDS}
            assert [league.text_choice(m.view,a).removeprefix("/choose ") for a in b["actions"]]==b["orders"]
    finally:
        m.battle.close()
    data.save_gzip(rootfile(i),cases)


def arm_key(arm,u,k):
    if u==0:
        return "initial"
    return arm


def shardfile(seed,arm,u,k):
    return RUN/"rollouts"/arm_key(arm,u,k)/f"{seed}-{u}-{k}.pkl.gz"


@torch.no_grad()
def collect(task):
    s,arm,u,k=task
    dest=shardfile(*task)
    if dest.exists():return
    actor=frozen(s,arm,u)
    games=manifest()["rounds"][str(s)][u]["games"][SHARD*k:SHARD*(k+1)]
    episodes=[]
    for game in games:
        m=data.Match()
        league.league_opponent(m,game["op"],game["own"],game["foe"])
        sim=game["sim"]
        m.reset(game["own"],game["foe"],sim,game["seat"],preview="native")
        torch.manual_seed(sim+700000000)
        rng=torch.Generator().manual_seed(sim+87000000)
        frames=[]; actions=[];old=[];values=[]
        while True:
            f=frame(s,m.obs(),m.view)
            z,v=actor([f]);dist=Categorical(logits=z[0]/TEMP)
            a=torch.multinomial(dist.probs,1,generator=rng).item()
            done,reward=m.step(f["pairs"][a].tolist())
            frames.append(f);actions.append(a);old.append(float(dist.logits[a]));values.append(float(v))
            if done:break
        carry=0.;adv=np.empty(len(values),np.float32)
        for j in reversed(range(len(values))):
            carry=(reward if j==len(values)-1 else values[j+1])-values[j]+.95*carry
            adv[j]=carry
        episodes.append(dict(**game,frames=frames,actions=actions,old=old,values=values,adv=adv,
                             reward=reward,lineup=m.lineup,opp_lineup=m.opponent.lineup,turns=m.battle.turn))
    data.save_gzip(dest,episodes)


def tasks(u):
    seen=set()
    jobs=[]
    for k in range((CORE+304)//SHARD):
        for s in data.SEEDS:
            for arm in ARMS:
                if k>=CORE//SHARD and arm!=ARMS[0]:continue
                job=(s,arm,u,k);dest=shardfile(*job)
                if dest not in seen and not dest.exists():
                    jobs.append(job);seen.add(dest)
    return jobs


def pool(fn,jobs,workers):
    if not jobs:return
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn"),initializer=init) as p:
        futures=[p.submit(fn,t) for t in jobs]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%32==0 or n==len(futures):print(n,"/",len(futures),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("lock","roots","collect"))
    ap.add_argument("--update",type=int,choices=range(UPDATES),default=0)
    ap.add_argument("--jobs",type=int,default=32)
    args=ap.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    init()
    if args.stage=="lock":make_manifest()
    elif args.stage=="roots":
        fixtures=data.read(study.OUT/"matrix.json")
        pool(reconstruct,[r["index"] for r in fixtures if r["boards"] and not rootfile(r["index"]).exists()],args.jobs)
    else:pool(collect,tasks(args.update),args.jobs)

