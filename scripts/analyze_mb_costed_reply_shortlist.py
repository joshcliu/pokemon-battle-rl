"""Rank legal reply alternatives by likelihood times learned value of modeling them correctly."""
import collections
from pathlib import Path
import numpy as np
import torch

import train_mb_decision_weighted_replies as fit

study,data,league,response=fit.study,fit.data,fit.league,fit.response
W=data.read(league.OUT/"weights.json")["weights"]


def labels():
    y=[]
    for g in data.read(fit.prev.SOURCE/"data.json")["fixtures"]:
        p=data.load_gzip(study.path(g,g["rep"]))
        for r in p["rows"]:
            y.append((g["index"],g["op"],g["validation"],r["changed"],min(.20,max(0.,r.get("gap",0.))),max(0.,r.get("gap",0.))))
    return y


def features(prob,codes):
    cells=prob.reshape(47,47)
    best=int(prob.argmax())
    first,second=codes//47,codes%47
    a,b=best//47,best%47
    left,right=cells.sum(1)[first],cells.sum(0)[second]
    same_left=first==a;same_right=second==b
    both_moves=(first>=7)&(second>=7)
    p=prob[codes]
    constant=lambda x:np.full(len(codes),x,dtype=float)
    return np.column_stack((constant(1),constant(prob[best]),constant(-(prob*np.log(prob.clip(1e-20))).sum()),
        p,p/prob[best],left,right,np.minimum(left,right),same_left,same_right,same_left&same_right,
        np.logical_xor(same_left,same_right),p*same_left,p*same_right,left*right,
        (first>0)&(first<7),(second>0)&(second<7),first>=27,second>=27,
        both_moves&((first-7)%5==(second-7)%5),both_moves&((first-7)%5>=3)&((second-7)%5>=3),
        (first>=7)&(a>=7)&((first-7)//5==(a-7)//5),(second>=7)&(b>=7)&((second-7)//5==(b-7)//5)))


def ridge(xs,ys,w):
    center=w@xs
    center[0]=0
    xc=xs-center
    scale=np.sqrt(w@(xc*xc)).clip(.04)
    z=xc/scale
    penalty=np.eye(z.shape[1])*.18
    penalty[0,0]=0
    theta=np.linalg.solve((z.T*w)@z+penalty,(z.T*w)@ys)
    return dict(center=center.tolist(),scale=scale.tolist(),coef=theta.tolist())


def predict(x,m):
    return np.clip(((x-m["center"])/m["scale"])@np.asarray(m["coef"]),0,.20)


@torch.no_grad()
def run(seed):
    b=fit.prev.bank();model=fit.prev.Frozen(study.inc.ev.gate.fitted(seed))
    meta=labels();assert len(meta)==len(b["y"])
    xt=[];yt=[];training=[];held=[]
    for ids in torch.arange(len(meta)).split(32):
        scores,_=model(b["x"][ids],b["prior"][ids])
        masses=response.dense_probs(scores,b["ids"][ids]).flatten(1).numpy().astype(float)
        for prob,i in zip(masses,ids.tolist(),strict=True):
            index,op,is_held,changed,cost,raw=meta[i];a,d=b["y"][i].tolist()
            truth=47*a+d if min(a,d)>=0 else -1
            support=bool(b["support"][i]);assert np.isclose(prob.sum(),1.,atol=5e-6)
            assert index==int(b["fixture"][i]) and is_held==bool(b["held"][i])
            if not is_held:
                if support:
                    xt.append(features(prob,np.array([truth]))[0]);yt.append(cost);training.append((index,op))
                continue
            valid=np.flatnonzero(prob>0)
            order=valid[np.argsort(-prob[valid],kind="stable")][:12]
            held.append(dict(index=index,op=op,changed=changed,cost=raw,target=truth,short=order,x=features(prob,order),p=prob[order]))
    counts=collections.Counter(i for i,_ in training)
    rng=np.random.default_rng(8941317+seed)
    bw={}
    for op,w in W.items():
        ids=sorted({i for i,o in training if o==op})
        bs=rng.exponential(size=len(ids));bs=w*bs/bs.sum()
        bw.update(dict(zip(ids,bs,strict=True)))
    w=np.array([bw[i]/counts[i] for i,_ in training]);assert np.isclose(w.sum(),1.)
    m=ridge(np.array(xt),np.array(yt),w)
    out=[]
    for row in held:
        order=row["short"];score=row["p"]*(.02+predict(row["x"],m))
        alt=np.r_[order[:1],order[1:][np.argsort(-score[1:],kind="stable")[:2]]]
        assert len(set(alt))==len(alt)==min(3,len(order)) and alt[0]==order[0]
        top=[bool(row["target"] in k) for k in (order[:3],alt)]
        out.append({k:row[k] for k in ("index","op","cost","changed")} | dict(hit=top))
    league.write_locked(study.OUT/f"reply-shortlist-{seed}.json",dict(seed=seed,fit=len(xt),model=m,rows=out))


def report():
    seeds=[data.read(study.OUT/f"reply-shortlist-{s}.json")["rows"] for s in data.SEEDS]
    rng=np.random.default_rng(530021)
    def ratio(x):
        return np.stack((x[...,0:2]/x[...,2:3],x[...,3:5]/x[...,5:6]),axis=-2)
    pooled=np.zeros(6);bootstrap=np.zeros((24000,6))
    for op,w in W.items():
        per=collections.defaultdict(list)
        for four in zip(*seeds,strict=True):
            r=four[0]
            assert all((q["op"],q["index"],q["cost"],q["changed"])==(r["op"],r["index"],r["cost"],r["changed"]) for q in four)
            if r["op"]!=op:continue
            hits=np.mean([q["hit"] for q in four],0)
            per[r["index"]].append(np.r_[r["cost"]*hits,r["cost"],r["changed"]*hits,r["changed"]])
        numerator=np.array([np.sum(x,axis=0) for x in per.values()])
        count=np.array([len(x) for x in per.values()])
        ids=rng.integers(len(count),size=(len(bootstrap),len(count)))
        pooled+=w*numerator.sum(0)/count.sum()
        bootstrap+=w*numerator[ids].sum(1)/count[ids].sum(1)[:,None]
    means=ratio(pooled);boot=ratio(bootstrap)
    gains=means[:,1]-means[:,0];interval=np.quantile(boot[:,:,1]-boot[:,:,0],[.025,.975],axis=0).T
    passed=bool(gains[0]>=.05)
    result=dict(metrics=means.tolist(),gains=gains.tolist(),intervals=interval.tolist(),advance=passed)
    league.write_locked(study.OUT/"reply-shortlist.json",result)
    md=["# Which three opposing moves are worth preparing for?","",
        "| Metric on 996 roster-disjoint turns | Three most likely orders | Most likely plus two chosen by expected cost | Change, points [paired 95%] |","|---|---:|---:|---:|"]
    for i,title in enumerate(("Fraction of total informed-planner gain covered","Observed order covered on decision-changing turns")):
        lo,hi=interval[i];md.append(f"| {title} | {means[i,0]:.2%} | {means[i,1]:.2%} | {100*gains[i]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    md+=["","The alternatives were selected using only their public probabilities and fitted cost if missed. Four checkpoint predictions on each turn stayed together in the matchup bootstrap.",
         "",("The cost-based list cleared the five-point threshold for a fresh full-game test." if passed else "The cost-based list fell below the prespecified five-point gain required for a fresh full-game test."),
         "","[Fitting and evaluation protocol](reply-shortlist-protocol.md) · [Forecast error breakdown](error-analysis.md) · [Full-game results](README.md)"]
    (study.OUT/"reply-shortlist.md").write_text("\n".join(md)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    data.init()
    refs=[Path(__file__),study.OUT/"reply-shortlist-protocol.md",study.OUT/"labels.json",study.previous.OUT/"fit-lock.json"]
    league.write_locked(study.OUT/"reply-shortlist-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    study.exp.pool(run,list(data.SEEDS),4);report()

