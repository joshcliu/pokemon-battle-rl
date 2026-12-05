"""Fit additive and identifiable partner-dependent action advantages on the same tournaments."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import analyze_mb_joint_identifiability as ident
import mb_contextual_credit as contextual
import mb_tactical_trust as trust
import mb_visited_transformer_data as data
from vgc_posttrain import batch_obs

NAME="sketch5-mb-separated-joint-credit"
RUN=data.league.ROOT/"runs"/NAME
OUT=data.league.ROOT/"results"/NAME
ARMS=("additivecredit","interactioncredit")
ORIGINAL=data.league.battle_policy


@torch.no_grad()
def encode(seed,raw,actions,forecast):
    model,encoder=contextual.trained(seed)
    phi=forecast[:,:len(contextual.previous.FEATURES)]
    pairs=torch.as_tensor(actions,dtype=torch.long)[None]
    tokens=contextual.contextual(encoder,raw["observation"])
    singles=[]
    with model.single.register_forward_hook(lambda _m,_x,y:singles.append(y[0].numpy())):
        learned=model(tokens,raw["observation"],pairs,torch.as_tensor(phi,dtype=torch.float32)[None],encoder)[0].numpy()
    assert len(singles)==2
    a,b=singles
    features=np.column_stack([a+b,a*b,np.abs(a-b),forecast,learned])
    p,dim,_=ident.design(actions)
    additive=p@features-features.mean(0)
    interaction=features-p@features
    if dim==0:
        assert np.max(np.abs(interaction))<1e-6
        interaction=np.zeros_like(interaction)
    return additive,interaction,p,dim


def cache(seed):
    items=[]
    for fixture in data.pick_fixtures():
        r=data.load_root(fixture["spec"][0])
        board=r["paths"]["searched"]
        a,b,p,dim=encode(seed,batch_obs(board["raw"]),board["actions"],board["features"])
        items.append(dict(index=r["index"],add=a,pair=b,p=p,dimensions=dim,base=board["base"]))
    data.dump(RUN/f"features-{seed}.pkl.gz",items)


def load_features(seed):
    import gzip,pickle
    with gzip.open(RUN/f"features-{seed}.pkl.gz","rb") as stream:
        return pickle.load(stream)


def regression(xs, targets, weights):
    x=np.concatenate(xs)
    y=np.concatenate(targets)
    w=np.concatenate([np.full(len(row),weight/len(row)) for row,weight in zip(xs,weights,strict=True)])
    w=w/w.sum()
    sd=np.sqrt(np.maximum(w@(x*x),1e-5))
    x=x/sd
    beta=np.linalg.solve((x.T*w)@x+np.eye(len(sd)),x.T@(w*y))
    return dict(sd=sd.tolist(),beta=beta.tolist())


def correction(x,fit):
    return (x/np.asarray(fit["sd"]))@np.asarray(fit["beta"])


def predictions(base,add,interaction,model):
    unary=correction(add,model["add"])
    pair=correction(interaction,model["pair"])
    logits=8*np.asarray(base)
    corrections=(unary,unary+pair)
    # A zero correction has no constraint on the scale of the other candidate.
    limits=[trust.bounded(logits,z)[0] for z in corrections if np.ptp(z)>=1e-10]
    scale=min(6.,*limits) if limits else 6.
    parent=int(np.argmax(base))
    updated=[logits+scale*z for z in corrections]
    ids=[parent if v[parent]>=v.max()-1e-9 else int(v.argmax()) for v in updated]
    assert all(trust.direct_kl(logits,v)<=trust.CAP+1e-6 and np.ptp(v-logits)<=trust.LOG_ODDS+1e-6 for v in updated)
    return ids,unary,pair,scale


def checkpoint(seed,arm=None):
    return OUT/f"model-{seed}.json"


def fit(seed,rows):
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    recs=load_features(seed)
    pairs=[]
    for item in recs:
        r=rows[item["index"]]
        y=np.mean(r["searched"]["outcomes"],axis=0)-item["base"]
        additive=item["p"]@y-y.mean()
        pair=y-item["p"]@y
        pairs.append((item,r,additive,pair))
    train=[row for row in pairs if not row[1]["validation"]]
    assert len(train)==192
    counts={op:sum(r["op"]==op for _,r,_,_ in train) for op in weights}
    importance=[weights[r["op"]]/counts[r["op"]] for _,r,_,_ in train]
    model={key:regression([p[0][key] for p in train],[p[j] for p in train],importance)
           for key,j in (("add",2),("pair",3))}
    data.league.v1.save(checkpoint(seed),model)
    results=[]
    for item,r,_,true_pair in pairs:
        idx,a,b,scale=predictions(item["base"],item["add"],item["pair"],model)
        y=np.mean(r["searched"]["outcomes"],axis=0)
        keep=int(np.argmax(item["base"]))
        results.append(dict(index=r["index"],sim=r["sim"],op=r["op"],own=r["own"],foe=r["foe"],validation=r["validation"],
             parent=keep,add=idx[0],pair=idx[1],gain=[float(y[i]-y[keep]) for i in idx],
             diff=float(y[idx[1]]-y[idx[0]]),changed=int(idx[1]!=idx[0]),dimensions=item["dimensions"],scale=scale,
             pair_prediction_energy=float(np.mean(b*b)),pair_target_energy=float(np.mean(true_pair*true_pair)),
             pair_alignment=float(np.mean(b*true_pair))))
    return results


def fit_all():
    inputs=(Path(__file__),OUT/"protocol.md",data.OUT/"data.json",Path(ident.__file__),Path(contextual.__file__),Path(trust.__file__),
            *[contextual.checkpoint(s) for s in data.SEEDS],*[RUN/f"features-{s}.pkl.gz" for s in data.SEEDS])
    data.league.write_locked(OUT/"inputs.json",{str(p.relative_to(data.league.ROOT)):data.league.v1.filehash(p) for p in inputs})
    rows={r["index"]:r for r in data.read(data.OUT/"data.json")["fixtures"]}
    models=[fit(s,rows) for s in data.SEEDS]
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    summaries={}
    for label,validation in (("fitting",False),("validation",True)):
        by_op={}
        total=np.zeros(5);boot=np.zeros((20000,5))
        rng=np.random.default_rng(492511)
        for op,w in weights.items():
            indices=[i for i,x in enumerate(models[0]) if x["validation"]==validation and x["op"]==op]
            items=np.array([[[*m[i]["gain"],m[i]["diff"],m[i]["changed"],m[i]["pair_alignment"]] for i in indices] for m in models]).mean(0)
            by_op[op]=items.mean(0).tolist()
            total+=w*items.mean(0)
            boot+=w*items[rng.integers(0,len(items),(len(boot),len(items)))].mean(1)
        metrics={name:dict(estimate=float(total[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
                 for j,name in enumerate((*ARMS,"interaction_minus_additive","changed","interaction_alignment"))}
        summaries[label]=dict(metrics=metrics,by_opponent=by_op)
    val=summaries["validation"]
    screen=any(val["metrics"][arm]["estimate"]>=.01 and sum(x[j]>0 for x in val["by_opponent"].values())>=2
               for j,arm in enumerate(ARMS))
    data.league.v1.save(OUT/"validation.json",dict(promote_both=screen,summary=summaries,
                         scores_by_seed=dict(zip(data.SEEDS,models,strict=True))))
    print("screen",screen,summaries,flush=True)


@functools.lru_cache(maxsize=4)
def coefficients(seed):
    return data.read(checkpoint(seed))


def policy(seed,own,foe,kind,arm):
    play=ORIGINAL(kind,seed,own,foe,"candidate")
    if kind=="actor":
        return play
    @torch.no_grad()
    def choose(match,view,obs):
        def rerank(transformer,raw,board,s,prior,beta):
            original,record=data.search_value.capture(transformer,raw,board,s,prior,beta)
            if record is None:
                return original
            ad,interaction,_,_=encode(seed,raw,np.asarray(record["actions"]),np.asarray(record["features"],np.float32))
            chosen,_,_,_=predictions(record["base"],ad,interaction,coefficients(seed))
            return {**original,"action":record["actions"][chosen[ARMS.index(arm)]]}
        with patch.object(data.league,"plan",rerank):
            return play(match,view,obs)
    return choose


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("cache","fit"))
    ap.add_argument("--seed",type=int,choices=data.SEEDS)
    args=ap.parse_args()
    data.probe.init()
    if args.stage=="cache":
        assert args.seed in data.SEEDS
        cache(args.seed)
    else:
        fit_all()

