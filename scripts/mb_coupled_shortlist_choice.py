"""Fit a two-stage joint action policy against matched native terminal returns."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

import mb_fallen_ppo_proposals as prior
import train_mb_champion_proposal_coverage as proposals

source=proposals.study
data,s,league=source.data,source.s,source.league
NAME="sketch5-mb-coupled-shortlist-choice"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,SHORT,SEPARATE,JOINT=prior.COUNTER,"independentshortlistonly","independentshortlistchoice","coupledshortlistchoice"
ARMS=(BASE,SHORT,SEPARATE,JOINT)
SUBSETS=np.asarray(proposals.SUBSETS)


def lock():
    core=data.read(s.OUT/"inputs.json")
    used=set()
    for folder in [source.OUT,prior.OUT,prior.fallen.OUT,prior.conservative.OUT,source.incumbent.study.OUT,s.OUT,source.recent.OUT]:
        doc=data.read(folder/"inputs.json")
        for key in ("matrix","cases"):
            used.update(tuple(sorted((r["own"],r["foe"]))) for r in doc.get(key,[]))
    for group in (data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
                  data.read(source.parent.OUT/"native-order-lock.json")["matrix"]):
        used.update(tuple(sorted((r["own"],r["foe"]))) for r in group)
    prev=data.read(prior.OUT/"inputs.json")["matrix"]
    rng=np.random.default_rng(61793451)
    matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(core["validation_teams"],2,replace=False).tolist()
            k=tuple(sorted((a,b)))
            if k not in used:break
        else:raise ValueError("insufficient unused validation pairs")
        used.add(k)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prev[2*i+d],own=own,foe=foe,sim=1880970000+37*i+d))
    refs=[Path(__file__),OUT/"protocol.md",data.ROOT/"scripts/eval_mb_coupled_shortlist_choice.py",
          source.OUT/"boards.json",source.OUT/"returns.json",prior.fallen.OUT/"verified.json",
          prior.fallen.RUN/(BASE+".cjs"),Path(source.__file__)]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def packet(frame,raw_prior):
    x=frame["phi"].clip(-3,3)
    z=((raw_prior-raw_prior.max())/3.).clip(-3,0)
    actions=np.column_stack((x,z)).astype(np.float32)
    xs=proposals.features(frame,raw_prior)
    start=(.18*z[SUBSETS].sum(1)).astype(np.float32)
    start[0]+=.36
    return actions,xs,start


def option_features(actions,base_phi):
    base=np.broadcast_to(base_phi.clip(-3,3),actions[:,:-1].shape)
    return np.column_stack((actions,actions[:,:-1]-base)).astype(np.float32)


def boardfile(index):return RUN/"frames"/f"{index}.pkl.gz"


def recover(r):
    dest=boardfile(r["index"])
    if dest.exists():return
    b=data.load_gzip(source.rootfile(r["index"]))["board"]
    match=data.Match(independent=True)
    try:
        league.league_opponent(match,r["op"],r["own"],r["foe"])
        match.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        for turn in b["prefix"]:match.battle.step(turn["choices"])
        assert data.old.digest(match.obs())==b["digest"] and match.battle.turn==b["turn"]
        action=torch.tensor([b["actions"][0]])
        assert league.text_choice(match.view,b["actions"][0]).removeprefix("/choose ")==b["orders"][0]
        phi=s.ei.mechanics(match.view,action)[0]
        acts,x,lp=packet(b["frame"],b["prior"])
        data.save_gzip(dest,dict(p=x,q=option_features(acts,phi),start=lp))
    finally:match.battle.close()


class Heads(nn.Module):
    def __init__(self,px,qx):
        super().__init__()
        self.proposer=nn.Linear(px,1,bias=False)
        self.chooser=nn.Linear(qx,1)
        for par in self.parameters():nn.init.zeros_(par)
        for prefix,size in (("p",px),("q",qx)):
            self.register_buffer(prefix+"center",torch.zeros(size))
            self.register_buffer(prefix+"scale",torch.ones(size))

    def proposal(self,x,start):
        z=((x-self.pcenter)/self.pscale).clamp(-5,5)
        return (start+self.proposer(z).squeeze(-1)).log_softmax(-1)

    def choice(self,x):
        z=((x-self.qcenter)/self.qscale).clamp(-5,5)
        scores=self.chooser(z).squeeze(-1)[...,SUBSETS]
        fallback=torch.full_like(scores[...,:1],.30)
        return torch.cat((fallback,scores),-1).log_softmax(-1)


def modelpath(seed,arm):return RUN/"models"/f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def trained(seed,arm):
    ck=torch.load(modelpath(seed,arm),weights_only=True,map_location="cpu")
    assert (seed,arm)==(ck["seed"],ck["arm"])
    model=Heads(*ck["width"]);model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False)


def fit(seed):
    rows=[r for r in data.read(source.OUT/"boards.json") if r["board"] and not r["validation"]]
    outcomes={(r["index"],r["draw"]):r["scores"] for r in data.read(source.OUT/"returns.json")["rows"]}
    features=[data.load_gzip(boardfile(r["index"])) for r in rows]
    x,y,start=[torch.from_numpy(np.stack([v[k] for v in features])) for k in ("p","q","start")]
    observed=torch.tensor(np.asarray([[outcomes[r["index"],d] for d in range(4)] for r in rows]),dtype=torch.float32).mean(1)
    value=observed[:,np.column_stack((np.zeros(len(SUBSETS),dtype=int),SUBSETS+1))]-observed[:,:1,None]
    assert value.shape==(128,15,3) and torch.count_nonzero(value[:,:,0])==0
    w=np.random.default_rng(258728+seed).exponential(size=len(rows))
    for op in source.CHAMPIONS:
        mask=np.array([r["op"]==op for r in rows]);w[mask]*=.5/w[mask].sum()
    weights=torch.from_numpy(w.astype(np.float32))
    width=(x.shape[-1],y.shape[-1])
    for arm in (SEPARATE,JOINT):
        net=Heads(*width)
        for prefix,inputs in (("p",x),("q",y)):
            center=(weights[:,None]*inputs.mean(1)).sum(0)
            scale=((weights[:,None]*(inputs-center).square().mean(1)).sum(0)).sqrt().clamp_min(.10)
            getattr(net,prefix+"center").copy_(center);getattr(net,prefix+"scale").copy_(scale)
        with torch.no_grad():
            lp0=net.proposal(x,start);lq0=net.choice(y)
            p0,q0=lp0.exp(),lq0.exp()
        gen=torch.Generator().manual_seed(19833+seed)
        opt=torch.optim.Adam(net.parameters(),lr=.009)
        curve=[]
        for epoch in range(12):
            for ix in torch.randperm(len(rows),generator=gen).split(32):
                lp=net.proposal(x[ix],start[ix]);lq=net.choice(y[ix]);p,q=lp.exp(),lq.exp()
                if arm==JOINT:
                    mass=p[:,:,None]*q
                else:
                    mass=p[:,:,None]*q0[ix]+p0[ix,:,None]*q-p0[ix,:,None]*q0[ix]
                gain=(mass*value[ix]).sum((1,2))
                penalty=(p*(lp-lp0[ix])).sum(1)+(p0[ix]*(q*(lq-lq0[ix])).sum(2)).sum(1)
                loss=(weights[ix]*len(rows)*(-gain+.06*penalty)).mean()
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                p=net.proposal(x,start).exp();q=net.choice(y).exp();actual=(p[:,:,None]*q*value).sum((1,2))
                curve.append(dict(epoch=epoch+1,expected_gain=float(weights@actual)))
        dest=modelpath(seed,arm);dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".pending");torch.save(dict(model=net.state_dict(),width=width,seed=seed,arm=arm),tmp);tmp.replace(dest)
        league.write_locked(OUT/"models"/f"{arm}-{seed}.json",dict(seed=seed,arm=arm,boards=len(rows),curve=curve,hash=league.v1.filehash(dest)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","frames","fit"));p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="frames":
        roots=[r for r in data.read(source.OUT/"boards.json") if r["board"] and not r["validation"]]
        s.old.exp.pool(recover,[r for r in roots if not boardfile(r["index"]).exists()],a.jobs)
    else:s.old.exp.pool(fit,list(data.SEEDS),a.jobs)

