"""Fit an allied joint-action correction from paired terminal scores on fitting matchups."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_reply_conditioned_returns as study
import train_mb_decision_weighted_replies as reply

data,league=study.data,study.league
STRENGTHS=(0.,.125,.25,.5,1.)
CAP=.08
PROTECT={"protect","detect","wideguard","quickguard","kingsshield","spikyshield","banefulbunker","silktrap","burningbulwark","obstruct"}


def design(world,orders):
    """Combine the public search summary and switch, guard and targeting choices."""
    flags=[]
    for order in orders:
        pair=[part.strip().lower().split() for part in order.split(",")]
        assert len(pair)==2
        switches=[p[0]=="switch" for p in pair]
        guards=[p[0]=="move" and p[1] in PROTECT for p in pair]
        targets=[next((int(w) for w in p[2:] if w in ("-2","-1","1","2")),0) if p[0]=="move" else 0 for p in pair]
        flags.append([sum(switches),sum(guards),min(switches),min(guards),sum(switches)*sum(guards),
                      targets[0]>0 and targets[0]==targets[1],sum(t<0 for t in targets)])
    return np.column_stack((world,flags))


def load_rows():
    result=[]
    returns={e["index"]:e["draws"] for e in data.read(study.OUT/"returns.json")["rows"]}
    for r in data.read(study.OUT/"boards.json")["rows"]:
        replay=data.load_gzip(study.labels.path(r,r["rep"]))
        p=next(y for y in replay["rows"] if y["request"]==r["request"])
        idx=[p["baseline"],p["informed"]]
        assert [p["actions"][i] for i in idx]==r["actions"]
        ends=returns[r["index"]]
        board=data.load_gzip(study.root_path(r))
        assert all(e["digest"]==board["digest"] and e["orders"]==board["orders"] for e in ends)
        base=np.asarray(p["base"],float)[idx]
        assert base[0]>=base[1]-1e-7
        scores={m:np.mean([e["scores"][m] for e in ends],0) for m in ("natural","observed")}
        x=design(np.asarray(p["features"],float)[idx],board["orders"])
        result.append(dict(**r,x=x,base=base,q=scores["natural"],known=scores["observed"],same=sum(e["observed"]==e["natural"] for e in ends)))
    return result


def weighted(rows,values):
    weights=data.read(league.OUT/"weights.json")["weights"]
    return sum(w*np.mean([v for r,v in zip(rows,values,strict=True) if r["op"]==op],axis=0) for op,w in weights.items())


def estimate(rows,seed):
    weights=data.read(league.OUT/"weights.json")["weights"]
    w=np.array([-np.log((int.from_bytes(study.ranked("bootstrap",seed,r["index"])[:6],"big")+.5)/2**48) for r in rows])
    for op,target in weights.items():
        mask=np.array([r["op"]==op for r in rows])
        w[mask]*=target/w[mask].sum()
    dx=np.stack([r["x"][1]-r["x"][0] for r in rows])
    residual=np.array([np.diff(r["q"]-r["base"])[0] for r in rows])
    scale=np.sqrt(w@(dx*dx)).clip(.075)
    z=dx/scale
    theta=np.linalg.solve((z.T*w)@z+2*np.eye(z.shape[1]),(z.T*w)@residual)
    return (theta/scale).tolist()


def pick(base,x,coef,strength):
    j=int(np.argmax(base))
    if not strength:return j
    difference=(x-x[j])@np.asarray(coef)
    adjusted=base+np.clip(strength*difference,-CAP,CAP)
    return j if adjusted[j]>=adjusted.max()-1e-12 else int(adjusted.argmax())


def checkpoint(seed):return study.OUT/"models"/f"actor-{seed}.json"


def fit(seed):
    rows=[r for r in load_rows() if not r["validation"]]
    folds={}
    for op in league.OPPONENTS:
        group=sorted((r for r in rows if r["op"]==op),key=lambda r:study.ranked("fold",r["index"]))
        folds.update({r["index"]:i%5 for i,r in enumerate(group)})
    gain={}
    for f in range(5):
        coef=estimate([r for r in rows if folds[r["index"]]!=f],seed)
        for r in rows:
            if folds[r["index"]]!=f:continue
            gain[r["index"]]=[r["q"][pick(r["base"],r["x"],coef,s)]-r["q"][0] for s in STRENGTHS]
    mean=weighted(rows,[gain[r["index"]] for r in rows])
    s=STRENGTHS[np.flatnonzero(mean>=mean.max()-1e-12)[0]]
    league.write_locked(checkpoint(seed),dict(seed=seed,coef=estimate(rows,seed),strength=s,cap=CAP,grid=STRENGTHS,
                         fitting=len(rows),out_of_fold=mean.tolist()))
    print(seed,s,mean,flush=True)


@functools.lru_cache(maxsize=4)
def model(seed):return data.read(checkpoint(seed))


def policy(seed,arm,own,foe,audit):
    base=study.FOCUS if arm in (study.FOCUS,study.BOTH) else study.FROZEN
    original=reply.policy(seed,base,own,foe,audit)
    if arm==base:return original
    assert arm in (study.ACTOR,study.BOTH)
    params=model(seed)
    def act(m,view,raw):
        def plan(*args):
            res,record=study.labels.games.study.search.capture(*args)
            if record is None:return res
            audit["choices"]=audit.get("choices",0)+1
            if not params["strength"]:return res
            orders=[league.text_choice(view,a).removeprefix("/choose ") for a in record["actions"]]
            x=design(record["features"],orders)
            k=pick(np.asarray(record["base"]),x,params["coef"],params["strength"])
            selected=record["actions"][k]
            audit["changes"]=audit.get("changes",0)+int(selected!=res["action"])
            return dict(res,action=selected)
        with patch.object(league,"plan",plan):return original(m,view,raw)
    return act


def summary():
    rows=load_rows()
    rng=np.random.default_rng(132741)
    weights=data.read(league.OUT/"weights.json")["weights"]
    result={}
    for held,name in ((False,"fitting"),(True,"validation")):
        estimates=[];intervals=[]
        group=[r for r in rows if r["validation"]==held]
        columns=["observed","natural","interaction","forecast","fresh_reply_agreement","trained_choice"]
        effects=[]
        for r in group:
            natural=float(r["q"][1]-r["q"][0]);known=float(r["known"][1]-r["known"][0])
            m=model(r["seed"]);chosen=pick(r["base"],r["x"],m["coef"],m["strength"])
            effects.append([known,natural,known-natural,r["forecast_gain"],r["same"]/2,r["q"][chosen]-r["q"][0]])
        boot=np.zeros((24000,len(columns)));pooled=weighted(group,effects)
        for op,w in weights.items():
            x=np.asarray([v for r,v in zip(group,effects,strict=True) if r["op"]==op])
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        result[name]=dict(boards=len(group),metrics={k:dict(mean=pooled[j],interval=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,k in enumerate(columns)})
    league.write_locked(study.OUT/"branches.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=4);args=p.parse_args();data.init()
    refs=[Path(__file__),study.OUT/"returns.json",study.OUT/"boards.json"]
    league.write_locked(study.OUT/"fit-inputs.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    study.exp.pool(fit,list(data.SEEDS),min(args.jobs,4));summary()

