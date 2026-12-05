"""Use four matched draws per fitting board to decide between two public joint proposals."""
import argparse
import functools

import numpy as np

import mb_public_proposal_returns as study

data,league=study.data,study.league
# Descending order favors the smaller update in a tie.
CUTS=("never",.10,.05,.025,0.,"always")


def accepts(v,cut):
    if cut=="always":return True
    if cut=="never":return False
    return bool(v>cut)


def rows():
    returns={r["index"]:np.asarray(r["draws"],float) for r in data.read(study.OUT/"returns.json")["rows"]}
    return [dict(**r,y=returns[r["index"]][:,1]-returns[r["index"]][:,0]) for r in data.read(study.OUT/"boards.json")]


def average(group,values):
    w=data.read(league.OUT/"weights.json")["weights"]
    return sum(weight*np.mean([v for r,v in zip(group,values,strict=True) if r["op"]==op],0) for op,weight in w.items())


def ridge(group,seed):
    w=np.array([-np.log((int.from_bytes(study.key("weight",seed,r["index"])[:6],"big")+.5)/2**48) for r in group])
    for op,target in data.read(league.OUT/"weights.json")["weights"].items():
        mask=np.array([r["op"]==op for r in group]);w[mask]*=target/w[mask].sum()
    x=np.stack([r["x"] for r in group]);y=np.array([r["y"][:4].mean() for r in group])
    mu=w@x;scale=np.sqrt(w@np.square(x-mu)).clip(.03)
    z=(x-mu)/scale
    theta=np.linalg.solve((z.T*w)@z+np.eye(z.shape[1]),(z.T*w)@y)
    return dict(mean=mu.tolist(),scale=scale.tolist(),coef=theta.tolist(),offset=float(w@y))


def predict(m,x):
    return m["offset"]+float(((np.asarray(x)-m["mean"])/m["scale"])@m["coef"])


def filename(s):return study.OUT/"models"/f"chooser-{s}.json"


@functools.lru_cache(maxsize=4)
def model(s):return data.read(filename(s))


def fit(s):
    group=[r for r in rows() if not r["validation"]]
    folds={}
    for op in league.OPPONENTS:
        idx=sorted((r["index"] for r in group if r["op"]==op),key=lambda i:study.key("fold",i))
        folds.update({i:k%5 for k,i in enumerate(idx)})
    oof={}
    for k in range(5):
        m=ridge([r for r in group if folds[r["index"]]!=k],s)
        for r in group:
            if folds[r["index"]]==k:oof[r["index"]]=predict(m,r["x"])
    gains=average(group,[np.array([accepts(oof[r["index"]],c)*r["y"][:4].mean() for c in CUTS]) for r in group])
    j=next(i for i,g in enumerate(gains) if g>=gains.max()-1e-12)
    # For tied empirical returns, the strictest cutoff makes the fewest changes.
    cut=CUTS[j];accepted=[accepts(oof[r["index"]],cut) for r in group]
    m=ridge(group,s)
    rate=float(average(group,accepted))
    league.write_locked(filename(s),dict(**m,seed=s,cut=cut,training_acceptance=rate,oof=gains.tolist(),
                     cutoffs=CUTS,unused_draw_gain=float(average(group,[a*r["y"][4:].mean() for a,r in zip(accepted,group,strict=True)]))))
    print(s,cut,rate,gains,flush=True)


def summarize():
    group=[r for r in rows() if r["validation"]]
    results=[]
    for r in group:
        m=model(r["seed"]);take=accepts(predict(m,r["x"]),m["cut"])
        results.append([r["y"].mean(),take*r["y"].mean(),float(take),np.mean(r["y"]!=0)])
    point=average(group,results);rng=np.random.default_rng(9630015);boot=np.zeros((24000,len(point)))
    for o,w in data.read(league.OUT/"weights.json")["weights"].items():
        a=np.array([v for r,v in zip(group,results,strict=True) if r["op"]==o])
        boot+=w*a[rng.integers(len(a),size=(len(boot),len(a)))].mean(1)
    league.write_locked(study.OUT/"branches.json",{k:dict(mean=float(point[i]),interval=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,k in enumerate(("unrestricted","trained","acceptance","draws_different"))})


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=4);a=p.parse_args();data.init()
    refs=[Path(__file__),study.OUT/"inputs.json",study.OUT/"returns.json",study.OUT/"boards.json"]
    league.write_locked(study.OUT/"fitting.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    study.exp.pool(fit,list(data.SEEDS),min(a.jobs,4));summarize()

