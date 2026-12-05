"""Restore precursor features and distill a KL-regularized native terminal-return policy."""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mb_onpolicy_search_credit as parent

s,data,league=parent.s,parent.data,parent.league
NAME="sketch5-mb-executed-offer-distillation"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,PG,PUBLIC,DEEP=parent.BASE,parent.BRANCH,"publicexecutedofferawr","deepexecutedofferawr"
ARMS=(BASE,PG,PUBLIC,DEEP)


def lock():
    base=data.read(parent.OUT/"inputs.json");pool=data.read(s.OUT/"inputs.json")["validation_teams"]
    groups=[base["matrix"],data.read(data.ROOT/"results/sketch5-mb-public-move-locks/inputs.json")["matrix"],
            data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
            data.read(parent.source.parent.OUT/"native-order-lock.json")["matrix"]]
    for folder in (parent.prior.OUT,parent.prior.width.OUT,parent.prior.heads.OUT,parent.source.OUT,parent.archived.prior.OUT,
                   parent.archived.prior.fallen.OUT,parent.archived.prior.conservative.OUT,parent.source.incumbent.study.OUT,s.OUT,parent.source.recent.OUT):
        d=data.read(folder/"inputs.json");groups.extend(d[k] for k in ("cases","matrix") if k in d)
    used={tuple(sorted((r["own"],r["foe"]))) for group in groups for r in group}
    rng=np.random.default_rng(713524886);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist();key=tuple(sorted((a,b)))
            if key not in used:break
        else:raise ValueError("no new validation team pairs")
        used.add(key)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(base["matrix"][2*i+d],own=own,foe=foe,sim=1955000000+37*i+d))
    files=[Path(__file__),OUT/"protocol.md",parent.OUT/"inputs.json",Path(parent.__file__)]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))


def framepath(u,i):return RUN/"frames"/f"{u}-{i}.pkl.gz"


def content(seed,view,raw,pairs,ids,offers,x):
    framed=s.actor.frame(seed,{k:t[0].numpy() for k,t in raw.items()},view,only=pairs[ids].tolist())
    orig=s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)([framed])[0][0].detach().numpy().copy()
    return dict(frame=framed,original=orig,menu=np.array([[ids.index(j) for j in pair] for pair in offers],np.int64),x=x)


@torch.no_grad()
def restore(r):
    u,i=r["update"],r["index"];dest=framepath(u,i)
    if dest.exists():return
    ep=data.load_gzip(parent.episode_path(PG,u,i));b=ep["board"]
    if b is None:return
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(ep["lineup"],ep["opp_lineup"])
        for t in b["prefix"]:m.battle.step(t["choices"])
        assert data.old.digest(m.obs())==b["digest"]
        obs=data.batch_obs(m.obs());saved={}
        base_options=parent.options
        def capture(seed,view,pairs,ids,z):
            offered,x=base_options(seed,view,pairs,ids,z)
            saved.update(content(seed,view,obs,pairs,ids,offered,x))
            return offered,x
        learner=parent.Player(r["seed"],PG,u,r["own"],r["foe"],{})
        with patch.object(parent,"options",capture):_,packet=learner.act(m,m.view,obs,True)
        assert packet["actions"]==b["actions"]
        np.testing.assert_allclose(saved["x"],ep["frames"][b["frame"]]["x"],atol=1e-5,rtol=1e-6)
        data.save_gzip(dest,dict(**saved,digest=b["digest"],index=i,update=u))
    finally:m.battle.close()


def frames(u,jobs):
    rows=data.read(parent.OUT/"inputs.json")["training"][u]
    summaries=data.read(parent.OUT/f"trajectories-{parent.rollout_arm(PG,u)}-{u}.json")
    kept=[r for r,z in zip(rows,summaries,strict=True) if z["board"]]
    s.old.exp.pool(restore,[r for r in kept if not framepath(u,r["index"]).exists()],jobs)
    for r in kept:assert framepath(u,r["index"]).exists()
    league.write_locked(OUT/f"restored-{u}.json",dict(rows=len(kept),total=len(rows)))
    print("restored",len(kept),"physical search comparisons",flush=True)


class Classifier(nn.Module):
    def __init__(self,seed,width,deep):
        super().__init__()
        self.linear=nn.Linear(width,1,bias=False)
        nn.init.zeros_(self.linear.weight)
        self.core=s.actor.load(seed,s.original.fit.TARGET,s.actor.UPDATES) if deep else None
        self.register_buffer("prior",torch.from_numpy(parent.LOG_PRIOR.copy()))

    def forward(self,rows):
        features=torch.from_numpy(np.stack([r["x"] for r in rows]))
        scores=self.prior+self.linear(features).squeeze(-1)
        if self.core is not None:
            raw=self.core([r["frame"] for r in rows])[0]
            residual=raw-torch.from_numpy(np.stack([r["original"] for r in rows]))
            menu=torch.from_numpy(np.stack([r["menu"] for r in rows]))
            lookup=residual[torch.arange(len(rows))[:,None,None],menu].mean(-1)
            scores=scores+lookup-lookup[:,:1]
        return scores.log_softmax(-1)


def modelpath(a,k):return RUN/"models"/f"{a}-{k}.pt"


@lru_cache(maxsize=8)
def trained(arm,k):
    ck=torch.load(modelpath(arm,k),map_location="cpu",weights_only=True)
    assert (arm,k)==(ck["arm"],ck["seed"])
    net=Classifier(k,ck["width"],arm==DEEP);net.load_state_dict(ck["state"])
    return net.eval().requires_grad_(False)


def fit(seed):
    rows=[];q=[];opponents=[]
    for u in (0,1):
        labels=data.read(parent.OUT/f"counterfactuals-{u}.json")
        for r,y in zip(data.read(parent.OUT/"inputs.json")["training"][u],labels,strict=True):
            assert (y["index"],y["update"])==(r["index"],u)
            if r["seed"]!=seed or not y["games"]:continue
            ex=data.load_gzip(framepath(u,r["index"]));assert ex["digest"]==y["digest"]
            rows.append(ex);q.append(np.mean(y["scores"],axis=0));opponents.append(r["op"])
    q=torch.tensor(np.stack(q),dtype=torch.float32);prior=torch.tensor(parent.LOG_PRIOR)
    weight=np.zeros(len(rows))
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        mask=np.array([o==op for o in opponents]);assert mask.any()
        weight[mask]=w*len(rows)/mask.sum()
    weights=torch.tensor(weight,dtype=torch.float32)
    target=(prior+((q-(prior.exp()*q).sum(1,keepdim=True))/.25).clamp(-3,3)).softmax(1)
    ids=torch.arange(len(rows))
    for arm in (PUBLIC,DEEP):
        width=rows[0]["x"].shape[-1];net=Classifier(seed,width,arm==DEEP).eval()
        params=[dict(params=net.linear.parameters(),lr=.006)]
        if net.core is not None:
            params.extend([dict(params=net.core.encoder.pokemon_encoder.layers[-1].parameters(),lr=2e-5),
                           dict(params=net.core.head.parameters(),lr=1e-4)])
        opt=torch.optim.AdamW(params,weight_decay=.01,eps=1e-5)
        def run(ix):return net([rows[int(i)] for i in ix])
        with torch.no_grad():
            init=run(ids[:16]);torch.testing.assert_close(init,prior.expand_as(init),atol=8e-5,rtol=1e-5)
        gen=torch.Generator().manual_seed(895213+seed);curves=[]
        for epoch in range(8):
            for ix in ids[torch.randperm(len(ids),generator=gen)].split(24):
                lp=run(ix)
                loss=-(weights[ix]*(target[ix]*lp).sum(1)).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                lp=torch.cat([run(ix) for ix in ids.split(24)])
                curves.append(dict(epoch=epoch+1,changed=int((lp.argmax(-1)!=0).sum()),kl=float((lp.exp()*(lp-prior)).sum(1).mean()),
                    expected_gain=float((weights*((lp.exp()-prior.exp())*q).sum(1)).mean())))
        dest=modelpath(arm,seed);dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(".tmp")
        torch.save(dict(seed=seed,arm=arm,state=net.state_dict(),width=width),tmp);tmp.replace(dest)
        league.write_locked(OUT/"models"/f"{arm}-{seed}.json",dict(seed=seed,arm=arm,boards=len(rows),curves=curves,sha256=league.v1.filehash(dest)))
        print(seed,arm,len(rows),curves[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","frames","fit"));p.add_argument("--update",type=int,choices=(0,1),default=0);p.add_argument("--jobs",type=int,default=16)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="frames":frames(a.update,a.jobs)
    else:s.old.exp.pool(fit,list(data.SEEDS),4)

