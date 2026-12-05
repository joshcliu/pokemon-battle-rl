"""Replay one on-policy PPO update with controlled value gradients on the shared encoder."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import mb_onpolicy_final_critic as parent
import audit_mb_actor_critic_gradients as audit

s,data,league=parent.s,parent.data,parent.league
NAME="sketch5-mb-actor-first-joint-ppo"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,JOINT=parent.BASE,parent.ARMS[1]
CAP,PROJECT="cappedjointppo","projectedjointppo"
ARMS=(BASE,JOINT,CAP,PROJECT)


def lock():
    raw=data.read(parent.OUT/"native-order-lock.json")
    earlier=data.read(s.OUT/"inputs.json")
    matrix=raw["matrix"]
    pool=earlier["validation_teams"]
    used={tuple(sorted((r["own"],r["foe"]))) for g in (matrix,earlier["matrix"],earlier["cases"],data.fixture_bank(),
          s.old.matrix(),s.prior.fresh_matrix(),s.old.base.matrix(),data.read(s.prior.risk.OUT/"inputs.json")["matrix"]) for r in g}
    rng=np.random.default_rng(7214698)
    rows=[]
    for i in range(len(matrix)//2):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist()
            k=tuple(sorted((a,b)))
            if k not in used:break
        else:raise ValueError("exhausted fresh roster pairs")
        used.add(k)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            rows.append(dict(matrix[2*i+d],own=own,foe=foe,sim=1724160000+37*i+d))
    refs=[OUT/"protocol.md",Path(__file__),Path(parent.__file__),Path(audit.__file__),parent.OUT/"native-order-lock.json",
          parent.OUT/"gradient-audit.json",*[parent.ckpt(seed,JOINT,u) for seed in data.SEEDS for u in (2,3)]]
    league.write_locked(OUT/"inputs.json",dict(matrix=rows,seeds=list(data.SEEDS),fitting_games=[r for r in raw["training"] if r["update"]==2],
          hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def ckpt(seed,arm):
    return RUN/"models"/f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def learned(seed,arm):
    net=parent.model(seed,JOINT,2)
    state=torch.load(ckpt(seed,arm),map_location="cpu",weights_only=True)
    assert (state["seed"],state["arm"])==(seed,arm)
    net.load_state_dict(state["state"])
    return net.eval().requires_grad_(False)


def fit(task):
    seed,arm=task
    record=OUT/"updates"/f"{arm}-{seed}.json"
    if record.exists():
        if arm!=JOINT:assert data.read(record)["sha256"]==league.v1.filehash(ckpt(seed,arm))
        return
    packs,raw_adv,raw_target,weights=zip(*audit.records(seed,2),strict=True)
    x=[t["example"] for t in packs]
    a=torch.tensor([t["action"] for t in packs])
    old=torch.tensor([t["lp"] for t in packs])
    v0=torch.tensor([t["value"] for t in packs])
    adv=torch.tensor(raw_adv,dtype=torch.float32)
    target=adv+v0
    w=torch.tensor(weights,dtype=torch.float32)
    w/=w.mean()
    center=(w*adv).mean()
    adv=(adv-center)/(w*(adv-center).square()).mean().sqrt().clamp_min(.03)
    ref=torch.from_numpy(np.stack([b["start"] for b in x])).log_softmax(1)
    net=parent.model(seed,JOINT,2)
    layer=tuple(net.core.encoder.pokemon_encoder.layers[-1].parameters())
    optimizer=torch.optim.AdamW([{"params":layer,"lr":2e-5},{"params":net.core.head.parameters(),"lr":1e-4},
       {"params":net.public.parameters(),"lr":.003},{"params":net.critic.parameters(),"lr":.001}],eps=1e-5,weight_decay=.001)
    ids=torch.arange(len(x))
    rng=torch.Generator().manual_seed(285742+77*2+seed)
    def forward(ix):
        return net([x[int(i)] for i in ix],True)
    with torch.no_grad():
        b=[forward(ix) for ix in ids.split(24)]
        torch.testing.assert_close(torch.cat([lp for lp,v in b])[ids,a],old,atol=6e-5,rtol=1e-5)
        torch.testing.assert_close(torch.cat([v for lp,v in b]),v0,atol=1e-5,rtol=1e-5)
    counts=dict(steps=0,clipped=0,projected=0,opposing=0)
    for epoch in range(3):
        for ix in ids[torch.randperm(len(x),generator=rng)].split(32):
            lp,v=forward(ix)
            ratio=(lp[torch.arange(len(ix)),a[ix]]-old[ix]).exp()
            clip=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            kld=(lp.exp()*(lp-ref[ix])).sum(1)
            loss=(w[ix]*(-clip+.5*(v-target[ix]).square()+.08*kld)).mean()
            optimizer.zero_grad()
            if arm!=JOINT:
                gv=torch.autograd.grad((w[ix]*(.5*(v-target[ix]).square())).mean(),layer,retain_graph=True)
            loss.backward()
            if arm!=JOINT:
                ga=[p.grad-z for p,z in zip(layer,gv,strict=True)]
                dot=sum((g*z).sum() for g,z in zip(ga,gv,strict=True))
                aa=sum(g.square().sum() for g in ga)
                if dot<0:counts["opposing"]+=1
                if arm==PROJECT and dot<0 and aa>1e-20:
                    gv=[z-(dot/aa)*g for z,g in zip(gv,ga,strict=True)]
                    counts["projected"]+=1
                vv=sum(z.square().sum() for z in gv)
                mult=(aa/vv.clamp_min(1e-25)).sqrt().clamp(max=1.)
                counts["clipped"]+=int(mult<1)
                for p,g,z in zip(layer,ga,gv,strict=True):p.grad.copy_(g+mult*z)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            counts["steps"]+=1
    with torch.no_grad():
        after=torch.cat([forward(ix)[0] for ix in ids.split(24)])
    if arm==JOINT:
        expected=parent.model(seed,JOINT,3).state_dict()
        errors={k:float((v.detach()-expected[k]).abs().max()) for k,v in net.state_dict().items() if v.is_floating_point()}
        for k,v in net.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=1e-6,atol=2e-7)
        max_error=max(errors.values())
        file=parent.ckpt(seed,JOINT,3)
    else:
        max_error=None
        file=ckpt(seed,arm)
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix(".tmp")
        torch.save(dict(seed=seed,arm=arm,state=net.state_dict()),tmp)
        tmp.replace(file)
    league.write_locked(record,dict(seed=seed,arm=arm,counts=counts,decisions=len(x),changes=int((after.argmax(1)!=0).sum()),
                        control_max_error=max_error,sha256=league.v1.filehash(file)))
    print(seed,arm,counts,"control maximum error",max_error,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","fit"))
    p.add_argument("--jobs",type=int,default=12)
    args=p.parse_args()
    data.init()
    if args.stage=="lock":lock()
    else:s.old.exp.pool(fit,[(k,a) for k in data.SEEDS for a in ARMS[1:]],args.jobs)

