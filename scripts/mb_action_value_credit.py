"""Train a joint actor using cross-fitted terminal credits and logged action probabilities."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import mb_joint_actor_replication as replication
import mb_onpolicy_final_critic as parent
import train_mb_competitive_final_ppo as final

s,data,league=parent.s,parent.data,parent.league
NAME="sketch5-mb-action-value-credit"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE=parent.BASE
STATE,ACTION="statecreditfinalppo","actioncreditfinalppo"
ARMS=(STATE,ACTION)


def expit(z):
    return 1/(1+np.exp(-np.clip(z,-50,50)))


def logit(p):
    return np.log(p)-np.log1p(-p)


def lock():
    inp=data.read(parent.OUT/"native-order-lock.json")
    origin=data.read(s.OUT/"inputs.json")
    pool=origin["validation_teams"]
    panels=(inp["matrix"],origin["matrix"],origin["cases"],data.fixture_bank(),s.old.matrix(),s.prior.fresh_matrix(),
            s.old.base.matrix(),data.read(replication.OUT/"inputs.json")["matrix"],data.read(replication.control.OUT/"inputs.json")["matrix"],
            data.read(s.prior.risk.OUT/"inputs.json")["matrix"])
    used={tuple(sorted((r["own"],r["foe"]))) for g in panels for r in g}
    rng=np.random.default_rng(36369646)
    rows=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist()
            key=tuple(sorted((a,b)))
            if key not in used:break
        else:raise ValueError("exhausted selection fixtures")
        used.add(key)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            rows.append(dict(inp["matrix"][2*i+j],own=own,foe=foe,sim=1760580000+37*i+j))
    files=[Path(__file__),OUT/"protocol.md",parent.OUT/"native-order-lock.json",parent.OUT/"training.json",
           s.OUT/"inputs.json",league.OUT/"weights.json"]
    folds={}
    keys=sorted({tuple(sorted((r["own"],r["foe"]))) for r in inp["training"]})
    for i,k in enumerate(rng.permutation(len(keys))):
        folds[tuple(keys[k])]=i%4
    games=[dict(r,fold=folds[tuple(sorted((r["own"],r["foe"])))],source_sha256=league.v1.filehash(parent.episode_path(r,parent.ARMS[1]))) for r in inp["training"]]
    assert len(games)==768 and len(set(r["sim"] for r in games))==768
    league.write_locked(OUT/"inputs.json",dict(matrix=rows,games=games,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def experience():
    rows=[]
    mix=data.read(league.OUT/"weights.json")["weights"]
    games=data.read(OUT/"inputs.json")["games"]
    for g in games:
        packet=data.load_gzip(parent.episode_path(g,parent.ARMS[1]))
        assert packet["fixture"]["sim"]==g["sim"]
        n=len(packet["rows"])
        for j,z in enumerate(packet["rows"]):
            rows.append(dict(example=z["example"],a=z["action"],prob=np.exp(z["lp"]),y=packet["score"],fold=g["fold"],
                index=g["index"],pair=g["index"]//2,seed=g["seed"],op=g["op"],request=j,
                weight=mix[g["op"]]/sum(r["op"]==g["op"] for r in games)/n))
    return rows


def predictors(rows):
    public=np.stack([r["example"]["public"] for r in rows]).astype(float)
    mech=np.stack([r["example"]["frame"]["phi"] for r in rows]).astype(float)
    start=np.stack([r["example"]["start"] for r in rows]).astype(float)
    prob=np.exp(start-start.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    avg=np.einsum("ba,bad->bd",prob,public)
    ownmech=np.einsum("ba,bad->bd",prob,mech)
    state=np.column_stack([avg,public.std(1),ownmech])
    assert np.isfinite(state).all()
    state=np.repeat(state[:,None,:],3,axis=1)
    init=np.clip(public[:,:,3],.005,.995)
    avgbase=(prob*init).sum(1,keepdims=True)
    action=np.concatenate((state,public-avg[:,None],mech-ownmech[:,None]),axis=2)
    return [(state,np.repeat(logit(avgbase),3,axis=1)),(action,logit(init))]


def logistic(x,offset,y,w):
    w=w/w.sum()
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2)).clip(.01,None)
    design=np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-8,8)])
    def obj(beta):
        pred=offset+design@beta
        loss=w@(np.logaddexp(0,pred)-y*pred)+.035*(beta[1:]@beta[1:])
        grad=design.T@(w*(expit(pred)-y))
        grad[1:]+=.07*beta[1:]
        return loss,grad
    beta=np.zeros(design.shape[1])
    ridge=np.diag([0.]+[.07]*(len(beta)-1))
    for _ in range(40):
        loss,grad=obj(beta)
        if np.max(np.abs(grad))<1e-7:break
        prob=expit(offset+design@beta)
        hessian=design.T@((w*prob*(1-prob))[:,None]*design)+ridge
        step=np.linalg.solve(hessian,grad)
        rate=1.
        while obj(beta-rate*step)[0]>loss-1e-4*rate*(grad@step):
            rate*=.5
            if rate<1e-9:break
        beta-=rate*step
    assert np.max(np.abs(obj(beta)[1]))<1e-6
    return mu,sd,beta


def critics():
    rows=experience()
    n=len(rows)
    idx=np.arange(n)
    a=np.array([r["a"] for r in rows]);y=np.array([r["y"] for r in rows])
    weights=np.array([r["weight"] for r in rows])
    weights/=weights.sum()
    folds=np.array([r["fold"] for r in rows])
    estimates={}
    summaries={}
    for name,(all_x,base) in zip(ARMS,predictors(rows),strict=True):
        values=np.empty((n,3))
        fits=[]
        for k in range(4):
            train=idx[folds!=k];test=idx[folds==k]
            assert set(rows[i]["pair"] for i in test).isdisjoint(rows[i]["pair"] for i in train)
            mu,sd,beta=logistic(all_x[train,a[train]],base[train,a[train]],y[train],weights[train])
            z=np.clip((all_x[test]-mu)/sd,-8,8)
            values[test]=expit(base[test]+beta[0]+z@beta[1:])
            fits.append(dict(fold=k,train=len(train),test=len(test),mean=mu.tolist(),scale=sd.tolist(),weights=beta.tolist()))
        assert np.isfinite(values).all()
        if name==STATE:np.testing.assert_allclose(values,values[:,:1].repeat(3,axis=1),atol=1e-9)
        pred=values[idx,a]
        estimates[name]=values.astype(np.float32)
        summaries[name]=dict(brier=float(weights@(pred-y)**2),log_loss=float(-weights@(y*np.log(pred.clip(1e-8,1))+(1-y)*np.log((1-pred).clip(1e-8,1)))),folds=fits)
    prop=np.array([r["prob"] for r in rows])
    dest=RUN/"out-of-fold.npz"
    np.savez_compressed(dest,**estimates,fixture=np.array([r["index"] for r in rows]),chosen=a,request=np.array([r["request"] for r in rows]))
    league.write_locked(OUT/"critics.json",dict(models=summaries,decisions=n,games=768,clipped=int((1/prop>8).sum()),sha256=league.v1.filehash(dest)))
    print(n,"decisions",[(a,summaries[a]["brier"]) for a in ARMS],"weights capped",sum(1/prop>8),flush=True)


def filename(seed,arm):
    return RUN/"models"/f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def learned(seed,arm):
    net=final.FinalPolicy(seed)
    p=torch.load(filename(seed,arm),weights_only=True,map_location="cpu")
    assert (seed,arm)==(p["seed"],p["arm"])
    net.load_state_dict(p["state"])
    return net.eval().requires_grad_(False)


def fit(seed):
    rows=experience()
    n=len(rows)
    idlist=torch.arange(n)
    archive=np.load(RUN/"out-of-fold.npz")
    a=np.array([r["a"] for r in rows]);y=np.array([r["y"] for r in rows])
    np.testing.assert_array_equal(archive["chosen"],a)
    np.testing.assert_array_equal(archive["fixture"],[r["index"] for r in rows])
    np.testing.assert_array_equal(archive["request"],[r["request"] for r in rows])
    prop=np.array([r["prob"] for r in rows])
    assert np.all((prop>0)&(prop<=1+1e-6))
    x=[dict(r["example"]) for r in rows]
    frozen=s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)
    with torch.no_grad():
        for batch in idlist.split(32):
            old=frozen([x[int(i)]["frame"] for i in batch])[0].numpy()
            for k,i in enumerate(batch.tolist()):
                if rows[i]["seed"]==seed:
                    np.testing.assert_allclose(old[k],x[i]["frozen"],atol=6e-5,rtol=1e-5)
                x[i]["frozen"]=old[k].copy()
    start=torch.from_numpy(np.stack([f["start"] for f in x])).log_softmax(1)
    pi=start.exp()
    rng=np.random.default_rng(731429+seed)
    cluster=rng.exponential(size=max(r["pair"] for r in rows)+1)
    w=np.array([r["weight"]*cluster[r["pair"]] for r in rows])
    for op,share in data.read(league.OUT/"weights.json")["weights"].items():
        mask=np.array([r["op"]==op for r in rows])
        w[mask]*=share/w[mask].sum()
    weights=torch.tensor(w*n,dtype=torch.float32)
    for arm in ARMS:
        record=OUT/"updates"/f"{arm}-{seed}.json"
        file=filename(seed,arm)
        if record.exists():
            assert data.read(record)["sha256"]==league.v1.filehash(file)
            continue
        q=archive[arm].copy()
        q[np.arange(n),a]+=np.minimum(1/prop,8)*(y-q[np.arange(n),a])
        q=torch.from_numpy(q)
        adv=q-(pi*q).sum(1,keepdim=True)
        adv/=((weights[:,None]*pi*adv.square()).sum(1).mean().sqrt().clamp_min(.03))
        net=final.FinalPolicy(seed).eval()
        opt=torch.optim.AdamW([{"params":net.core.encoder.pokemon_encoder.layers[-1].parameters(),"lr":1e-5},
                {"params":net.core.head.parameters(),"lr":5e-5},{"params":net.public.parameters(),"lr":.0015}],eps=1e-5,weight_decay=.001)
        def logits(ix):
            return net([x[int(j)] for j in ix]).log_softmax(1)
        gen=torch.Generator().manual_seed(659624+seed)
        curves=[]
        with torch.no_grad():
            test=idlist[::35]
            before=torch.cat([logits(ix) for ix in test.split(32)])
            torch.testing.assert_close(before,start[test],atol=7e-5,rtol=1e-5)
        for epoch in range(4):
            for ix in idlist[torch.randperm(n,generator=gen)].split(64):
                lp=logits(ix)
                ratio=(lp-start[ix]).exp()
                clip=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                kl=(pi[ix]*(start[ix]-lp)).sum(1)
                loss=(weights[ix]*(-(pi[ix]*clip).sum(1)+.15*kl)).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                lp=torch.cat([logits(ix) for ix in idlist.split(32)])
                curves.append(dict(epoch=epoch+1,kl=float((weights*(pi*(start-lp)).sum(1)).mean()),
                    changed=int((lp.argmax(1)!=0).sum()),estimated_gain=float((weights*((lp.exp()-pi)*q).sum(1)).mean())))
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix(".tmp")
        torch.save(dict(arm=arm,seed=seed,state=net.state_dict()),tmp)
        tmp.replace(file)
        league.write_locked(record,dict(seed=seed,arm=arm,decisions=n,curves=curves,sha256=league.v1.filehash(file)))
        print(arm,seed,curves[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","critics","fit"))
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.stage=="lock":lock()
    elif args.stage=="critics":critics()
    else:s.old.exp.pool(fit,list(data.SEEDS),args.jobs)

