"""One offline round of policy improvement for a shortlist and its downstream decision."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import mb_staged_joint_credit as study

c,m,data,league,s,fit,p=study.c,study.m,study.data,study.league,study.s,study.fit,study.p
OUT=study.OUT
ARMS=(c.BASE,"independentcreditheads","executedmovecredit","proposervisitation","stagedjointcredit")


def chooser_samples(archive,visited):
    rows=[]
    for b,jstar in zip(archive,visited,strict=True):
        eligible=np.asarray([np.count_nonzero(pr)>1 for pr in b["prior"]])
        if not eligible.any():continue
        mass=np.full(3,.5/3)
        mass[jstar]+=.5
        mass*=eligible
        mass/=mass.sum()
        xs=[];ys=[];weights=[]
        for j in np.flatnonzero(eligible):
            ids=np.flatnonzero(b["prior"][j]>0)[1:]
            xs.extend(b["x"][j,ids])
            ys.extend(b["q"][j,ids]-b["q"][j,0])
            weights.extend([mass[j]/len(ids)]*len(ids))
        rows.append(dict(index=b["index"],seed=b["seed"],op=b["op"],x=np.array(xs),y=np.array(ys),w=np.array(weights)))
    return rows


def fit_chooser(rows):
    weights=fit.solve(rows,[1.])[0]
    cells=[[r for r in rows if r["seed"]==k and r["op"]==op] for k in data.SEEDS for op in league.OPPONENTS]
    assert all(cells)
    rng=np.random.default_rng(89193053)
    boots=[]
    for _ in range(64):
        sampled=[cell[i] for cell in cells for i in rng.integers(len(cell),size=len(cell))]
        boots.append(fit.solve(sampled,[1.])[0])
    return weights,np.array(boots)


def chosen(x,priors,critic):
    beta,boots=critic
    score=x@beta-(x@boots.T).std(axis=-1,ddof=1)
    assert np.all(score[...,0]==0)
    return np.where(priors>0,score,-np.inf).argmax(axis=-1)


def proposer(boards,key):
    x=torch.tensor(np.stack([b["p"] for b in boards]),dtype=torch.float32)
    y=torch.tensor(np.stack([b[key] for b in boards]),dtype=torch.float32)
    y=y-y[:,:1]
    weights=data.read(league.OUT/"weights.json")["weights"]
    w=torch.tensor([weights[b["op"]]/sum(z["op"]==b["op"] for z in boards) for b in boards],dtype=torch.float32)
    np.testing.assert_allclose(float(w.sum()),1,atol=1e-6)
    fixed=torch.as_tensor(p.pilot.old.LOG_PRIOR,dtype=torch.float32)
    v=torch.zeros(x.shape[-1],requires_grad=True)
    opt=torch.optim.Adam([v],lr=.015)
    for _ in range(40):
        log_pi=(fixed+x@v).log_softmax(-1)
        prob=log_pi.exp()
        objective=(prob*(y-.06*(log_pi-fixed))).sum(-1)
        loss=-(w*objective).sum()+.002*v.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    return v.detach().numpy()


def proposal_choice(x,params):
    return int((p.pilot.old.LOG_PRIOR+x@params).argmax())


def train():
    refs=[c.OUT/"large-fit-lock.json",OUT/"inputs.json"]
    league.write_locked(OUT/"fit-lock.json",study.manifest(refs))
    # Only singly observed, newly sampled training boards enter the preliminary chooser.
    new=[r for r in fit.fit_rows(fit.LARGE_CTX) if r["index"]>=1000]
    initial=fit_chooser(new)
    archive=[]
    for r in data.read(c.OUT/"archive-boards.json"):
        i=r["index"]
        current=data.load_gzip(c.rootfile(i));old=data.load_gzip(m.rootfile(i))
        assert current["digest"]==old["digest"] and current["actions"]==old["actions"]
        x=np.concatenate((current["public"],current["latent"]),axis=-1)
        records=[data.read(m.drawpath(i,d)) for d in m.DRAWS]
        assert all(rec["digest"]==old["digest"] for rec in records)
        q=np.mean([rec["scores"] for rec in records],axis=0)
        selected=chosen(x,current["prior"],initial)
        archive.append(dict(index=i,seed=r["seed"],op=r["op"],p=old["p"],prior=current["prior"],x=x,q=q,
                            baseline=q[:,0],coupled=q[np.arange(3),selected],selected=selected))
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            group=sorted((b for b in archive if (b["seed"],b["op"])==(k,op)),key=lambda b:s.digest("staged-fold",b["index"]))
            for j,b in enumerate(group):b["fold"]=j%4
    pv=[proposer(archive,source) for source in ("baseline","coupled")]
    visits=np.zeros(len(archive),int)
    for fold in range(4):
        beta=proposer([b for b in archive if b["fold"]!=fold],"coupled")
        for i,b in enumerate(archive):
            if b["fold"]==fold:visits[i]=proposal_choice(b["p"],beta)
    finals=[fit_chooser(new+chooser_samples(archive,where)) for where in (np.zeros(len(archive),int),visits)]
    ckpt=dict(initial=[entry.tolist() for entry in initial],proposers=[v.tolist() for v in pv],
               choosers=[[entry.tolist() for entry in critic] for critic in finals])
    league.write_locked(OUT/"heads.json",ckpt)
    league.write_locked(OUT/"training.json",dict(new_boards=len(new),archive=len(archive),
        first_overrides=int(sum(np.count_nonzero(b["selected"]) for b in archive)),
        changed_target_menus=int(sum(np.count_nonzero(b["baseline"]!=b["coupled"]) for b in archive)),
        different_fitted_proposals=sum(proposal_choice(b["p"],pv[0])!=proposal_choice(b["p"],pv[1]) for b in archive),
        out_of_fold_shortlist_visits=np.bincount(visits,minlength=3).tolist(),folds={str(b["index"]):b["fold"] for b in archive}))


@lru_cache(maxsize=1)
def heads():
    raw=data.read(OUT/"heads.json")
    return [np.array(v,dtype=np.float32) for v in raw["proposers"]],[(np.array(v),np.array(rep)) for v,rep in raw["choosers"]]


def components(arm):
    j=ARMS.index(arm)-1
    assert 0<=j<4
    return j%2,j//2


def policy(seed,arm,own,foe,audit):
    if arm==c.BASE:return p.policy(seed,c.BASE,own,foe,audit)
    prop_id,chooser_id=components(arm)
    props,critics=heads()
    player=p.previous.Player(seed,own,foe,c.BASE,audit)
    player.arm=p.previous.PROPOSE;player.params=(props[prop_id],None)
    def act(match,view,raw):
        a,packet=m.observe(player,match,view,raw)
        if packet is None or np.count_nonzero(packet["prior"])==1:return a
        x=np.column_stack((packet["features"],c.contextual(raw,view,packet["actions"])))
        j=int(chosen(x,packet["prior"],critics[chooser_id]))
        audit["chooser_offers"]=audit.get("chooser_offers",0)+1
        audit["chooser_changes"]=audit.get("chooser_changes",0)+int(j!=0)
        return packet["actions"][j]
    return act


if __name__=="__main__":
    data.init();train()

