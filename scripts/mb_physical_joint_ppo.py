"""Fit the same two decision heads with clipping on routes or on physical joint orders."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import train_mb_staged_joint_credit as staged

j,c,m,p,data,league,s=staged.study,staged.c,staged.m,staged.p,staged.data,staged.league,staged.s
NAME="sketch5-mb-physical-joint-ppo"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,ROUTE,PHYSICAL=c.BASE,"routejointppo","physicaljointppo"
ARMS=(BASE,ROUTE,PHYSICAL)


def lock():
    cfg=data.read(c.OUT/"inputs.json")
    bank=sorted(data.read(s.OUT/"inputs.json")["validation_teams"])
    blocked={c.pair(r) for r in (*cfg["matrix"],*cfg["held"])}
    for folder in (c.replication.OUT,m.OUT,p.OUT):
        blocked.update(c.pair(r) for r in data.read(folder/"inputs.json")["matrix"])
    used=set()
    for f in sorted((data.ROOT/"results").glob("sketch5-mb-*/inputs.json")):
        if f.parent==OUT:continue
        d=data.read(f)
        if not isinstance(d,dict):continue
        for key in ("matrix","cases"):
            rows=d.get(key)
            if not isinstance(rows,list):continue
            for r in rows:
                if isinstance(r,dict) and r.get("own") in bank and r.get("foe") in bank:
                    used.add((r.get("seed"),r.get("op"),c.pair(r)))
    rng=np.random.default_rng(41215162);universe=sorted(set(combinations(bank,2))-blocked)
    chosen=set();matrix=[]
    for i in range(128):
        a,b=cfg["matrix"][2*i:2*i+2]
        allowed=[t for t in universe if t not in chosen and (a["seed"],a["op"],t) not in used]
        t=allowed[int(rng.integers(len(allowed)))];chosen.add(t)
        own,foe=t if rng.integers(2) else t[::-1]
        for direction,r in enumerate((a,b)):
            matrix.append(dict(r,own=(own,foe)[direction],foe=(foe,own)[direction],sim=2021051000+47*i+direction))
    assert len(chosen)==128 and chosen.isdisjoint(blocked)
    refs=[OUT/"protocol.md",Path(__file__),data.ROOT/"scripts/eval_mb_physical_joint_ppo.py",c.OUT/"inputs.json",
          c.OUT/"large-fit-lock.json",j.OUT/"opportunity.json",j.OUT/"recount.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,archive=cfg["archive"],training=cfg["training"],blocked_pairs=len(blocked),hashes=j.manifest(refs)))


def bank():
    cfg=data.read(OUT/"inputs.json");items=[]
    for r in cfg["archive"]+cfg["training"]:
        i=r["index"];archive=i<1000
        obj=data.load_gzip(c.rootfile(i))
        b=obj if archive else obj["board"]
        if b is None:continue
        if archive:
            f=data.load_gzip(m.rootfile(i));assert f["digest"]==b["digest"]
            prop=f["p"];assert prop.shape[0]==3
            width=prop.shape[1]
        else:
            prop=np.zeros((1,width))
        menus=b["actions"]
        orders={}
        mapping=np.zeros((3,4,12))
        for h,menu in enumerate(menus):
            for k,order in enumerate(menu):
                physical=orders.setdefault(tuple(order),len(orders))
                mapping[h,k,physical]=1
        paths=[(m.drawpath if archive else c.drawpath)(i,d) for d in (m.DRAWS if archive else c.TRAIN_DRAWS)]
        labels=[data.read(path) for path in paths]
        assert all(z["digest"]==b["digest"] for z in labels)
        q=np.zeros(12)
        vals=np.mean([v["scores"] for v in labels],axis=0)
        for h,menu in enumerate(menus):
            for k,order in enumerate(menu):q[orders[tuple(order)]]=vals[h,k]
        np.testing.assert_allclose((mapping@q)[:len(menus)],vals,atol=1e-8)
        prior=np.zeros(3);prior[:len(menus)]=np.exp(p.pilot.old.LOG_PRIOR) if archive else 1.
        cond=np.tile([1.,0.,0.,0.],(3,1));cond[:len(menus)]=b["prior"]
        px=np.zeros((3,width));px[:len(menus)]=prop-prop[:1]
        raw=np.concatenate((b["public"],b["latent"]),axis=-1)
        cx=np.zeros((3,4,raw.shape[-1]));cx[:len(menus)]=raw
        items.append(dict(index=i,op=r["op"],prop=prior,cond=cond,px=px,cx=cx,mapping=mapping,q=q))
    weights=data.read(league.OUT/"weights.json")["weights"]
    arr={k:torch.tensor(np.stack([r[k] for r in items]),dtype=torch.float64) for k in ("prop","cond","px","cx","mapping","q")}
    arr["w"]=torch.tensor([weights[r["op"]]/sum(t["op"]==r["op"] for t in items) for r in items],dtype=torch.float64)
    np.testing.assert_allclose(arr["w"].sum(),1,atol=1e-9)
    arr["prop"]/=arr["prop"].sum(-1,keepdim=True)
    arr["cond"]/=arr["cond"].sum(-1,keepdim=True)
    arr["old"]=arr["prop"][:,:,None]*arr["cond"]
    arr["p_scale"]=(arr["px"].square()*(arr["w"][:,None]*arr["prop"])[:,:,None]).sum((0,1)).sqrt().clamp_min(.001)
    arr["c_scale"]=(arr["cx"].square()*(arr["w"][:,None,None]*arr["old"])[:,:,:,None]).sum((0,1,2)).sqrt().clamp_min(.001)
    arr["px"]/=arr["p_scale"];arr["cx"]/=arr["c_scale"]
    return arr


def probabilities(d,a,b):
    def update(prior,residual):
        return (prior.clamp_min(1e-30).log()+residual).masked_fill(prior==0,-1e6).softmax(-1)
    prop=update(d["prop"],d["px"]@a)
    cond=update(d["cond"],d["cx"]@b)
    return prop[:,:,None]*cond


def term(prob,old,advantage):
    ratio=prob/old.clamp_min(1e-20)
    clipped=torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)
    gain=(old*clipped).sum(-1)
    kl=(prob*(prob.clamp_min(1e-30).log()-old.clamp_min(1e-30).log())).sum(-1)
    return gain,kl


def objective(d,prob,level):
    incidence=d["mapping"].flatten(1,2)
    routes=prob.flatten(1);old=d["old"].flatten(1)
    collapse=lambda x:(x[:,None,:]@incidence).squeeze(1)
    old_phys=collapse(old)
    advantage=d["q"]-(old_phys*d["q"]).sum(-1,keepdim=True)
    if level==PHYSICAL:return term(collapse(routes),old_phys,advantage)
    return term(routes,old,(incidence@advantage[:,:,None]).squeeze(-1))


def fit():
    d=bank()
    def init():return (torch.zeros(d["px"].shape[-1],dtype=torch.float64,requires_grad=True),
                       torch.zeros(d["cx"].shape[-1],dtype=torch.float64,requires_grad=True))
    a,b=init();start=probabilities(d,a,b);np.testing.assert_allclose(start.detach(),d["old"],atol=1e-12)
    grads=[]
    for arm in (ROUTE,PHYSICAL):
        init_gain,kl=objective(d,start,arm)
        grads.append(torch.autograd.grad((d["w"]*(init_gain-.03*kl)).sum(),(a,b),retain_graph=True))
    np.testing.assert_allclose(torch.cat(grads[0]),torch.cat(grads[1]),atol=1e-10)
    # Move probability between two routes leading to one physical order on a measured three-menu board.
    changed=start.detach().clone();flat=changed.flatten(1);test=None
    for i,mapping in enumerate(d["mapping"].flatten(1,2)):
        valid=d["old"][i].flatten()>0
        for column in mapping.T:
            ids=torch.nonzero((column>0)&valid).ravel()
            if len(ids)>1:test=(i,*ids[:2].tolist());break
        if test:break
    assert test
    i,u,v=test;mass=flat[i,u].item()*.6;flat[i,u]-=mass;flat[i,v]+=mass
    g,k=objective(d,changed,PHYSICAL);g0,k0=objective(d,start,PHYSICAL)
    np.testing.assert_allclose([g[i],k[i]],[g0[i].item(),k0[i].item()],atol=1e-12)
    assert objective(d,changed,ROUTE)[1][i]>.001
    diagnostics={}
    for arm in (ROUTE,PHYSICAL):
        a,b=init();optimizer=torch.optim.Adam([a,b],lr=.015)
        for _ in range(40):
            prob=probabilities(d,a,b);gain,kl=objective(d,prob,arm)
            loss=(d["w"]*(-gain+.03*kl)).sum()+.002*(a.square().sum()+b.square().sum())
            optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            pi=probabilities(d,a,b)
            summary={k:float((d["w"]*objective(d,pi,k)[1]).sum()) for k in (ROUTE,PHYSICAL)}
            expected=(pi[:,:,:,None]*d["mapping"]*d["q"][:,None,None,:]).sum((1,2,3))
            base=(d["old"][:,:,:,None]*d["mapping"]*d["q"][:,None,None,:]).sum((1,2,3))
            summary["training_expected_gain"]=float(d["w"]@(expected-base))
            diagnostics[arm]=summary
        league.write_locked(OUT/(arm+".json"),dict(proposer=(a/d["p_scale"]).detach().tolist(),chooser=(b/d["c_scale"]).detach().tolist()))
    league.write_locked(OUT/"fit.json",dict(boards=len(d["w"]),initial_gradient_check=True,physical_invariance_check=True,diagnostics=diagnostics))


@lru_cache(maxsize=2)
def head(arm):
    h=data.read(OUT/(arm+".json"));return np.array(h["proposer"],np.float32),np.array(h["chooser"])


def choice(x,prior,beta):
    return int(np.where(prior>0,np.log(np.maximum(prior,1e-30))+x@beta,-np.inf).argmax())


def policy(seed,arm,own,foe,audit):
    if arm==BASE:return p.policy(seed,BASE,own,foe,audit)
    a,b=head(arm);player=p.previous.Player(seed,own,foe,BASE,audit);player.arm=p.previous.PROPOSE;player.params=(a,None)
    def act(match,view,raw):
        fallback,packet=m.observe(player,match,view,raw)
        if packet is None or np.count_nonzero(packet["prior"])==1:return fallback
        x=np.column_stack((packet["features"],c.contextual(raw,view,packet["actions"])))
        k=choice(x,packet["prior"],b)
        audit["chooser_offers"]=audit.get("chooser_offers",0)+1
        audit["chooser_changes"]=audit.get("chooser_changes",0)+int(k!=0)
        return packet["actions"][k]
    return act


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("lock","fit"))
    args=ap.parse_args();data.init()
    if args.stage=="lock":lock()
    else:fit()

