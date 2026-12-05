"""Fit paired root-action advantage critics with board-grouped calibration."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

import mb_contextual_move_credit as study

data,league,s,model=study.data,study.league,study.s,study.model
OUT,RUN=study.OUT,study.RUN
SMALL_PUBLIC,SMALL_CTX,LARGE_PUBLIC,LARGE_CTX=("publiccriticsmall","tokencriticsmall","publiccriticlarge","tokencriticlarge")
ARMS=(study.BASE,SMALL_PUBLIC,SMALL_CTX,LARGE_PUBLIC,LARGE_CTX)
GRID=(.001,.01,.1,1.,10.)


def checkpoint(arm):
    return OUT/"models"/(arm+".json")


@lru_cache(maxsize=4)
def params(arm):
    cfg=data.read(checkpoint(arm))
    return np.array(cfg["weights"]),np.array(cfg["bootstrap"])


def features(packet,arm):
    if arm in (SMALL_PUBLIC,LARGE_PUBLIC):return packet["public"]
    return np.concatenate((packet["public"],packet["latent"]),axis=-1)


def choose(packet,arm):
    x=features(packet,arm)
    v,rep=params(arm)
    predicted=x@v
    lower=predicted-(x@rep.T).std(axis=-1,ddof=1)
    assert np.all(x[0]==0) and lower[0]==0
    return int(np.where(packet["prior"]>0,lower,-np.inf).argmax()),predicted


def policy(k,arm,own,foe,audit):
    if arm==study.BASE:return study.p.policy(k,study.BASE,own,foe,audit)
    player=study.p.previous.Player(k,own,foe,study.BASE,audit)
    def act(m,view,raw):
        a,packet=model.observe(player,m,view,raw)
        if packet is None or (packet["prior"]>0).sum()==1:return a
        observed=dict(public=packet["features"],prior=packet["prior"])
        if arm in (SMALL_CTX,LARGE_CTX):observed["latent"]=study.contextual(raw,view,packet["actions"])
        j,_=choose(observed,arm)
        result=packet["actions"][j]
        audit["critic_offers"]=audit.get("critic_offers",0)+1
        audit["critic_overrides"]=audit.get("critic_overrides",0)+int(result!=a)
        return result
    return act


def fit_rows(arm):
    samples=[]
    archive=data.read(OUT/"archive-boards.json")
    new=data.read(OUT/"training-boards.json") if arm in (LARGE_PUBLIC,LARGE_CTX) else []
    for row in archive+new:
        if not row["eligible"]:continue
        i=row["index"]
        archived=i<1000
        b=data.load_gzip(study.rootfile(i))
        if not archived:b=b["board"]
        paths=[(model.drawpath if archived else study.drawpath)(i,d) for d in (model.DRAWS if archived else study.TRAIN_DRAWS)]
        rec=[data.read(path) for path in paths]
        assert all(z["digest"]==b["digest"] and z["index"]==i for z in rec)
        q=np.mean([v["scores"] for v in rec],axis=0)
        x=features(b,arm)
        menus=[(j,np.flatnonzero(pr>0)[1:]) for j,pr in enumerate(b["prior"]) if (pr>0).sum()>1]
        if not menus:continue
        feats=[];y=[];w=[]
        for j,ids in menus:
            feats.extend(x[j,ids]);y.extend(q[j,ids]-q[j,0]);w.extend([1/(len(menus)*len(ids))]*len(ids))
        samples.append(dict(index=i,op=row["op"],seed=row["seed"],x=np.array(feats),y=np.array(y),w=np.array(w)))
    return samples


def stack(rows):
    weights=data.read(league.OUT/"weights.json")["weights"]
    xs=[];ys=[];ws=[]
    for op,weight in weights.items():
        group=[r for r in rows if r["op"]==op]
        assert group
        for r in group:
            xs.append(r["x"]);ys.append(r["y"]);ws.append(weight*r["w"]/len(group))
    return np.concatenate(xs).astype(np.float64),np.concatenate(ys),np.concatenate(ws)


def solve(rows,penalties):
    x,y,w=stack(rows)
    rms=np.sqrt(w@np.square(x)).clip(.001)
    z=x/rms
    gram=(z.T*w)@z
    xy=z.T@(w*y)
    eye=np.eye(gram.shape[0])
    return [np.linalg.solve(gram+ridge*eye,xy)/rms for ridge in penalties]


def fit(arm):
    rows=fit_rows(arm)
    buckets=[[r for r in rows if (r["seed"],r["op"])==(k,op)] for k in data.SEEDS for op in league.OPPONENTS]
    for cell in buckets:
        cell.sort(key=lambda r:s.digest("ctx-value-fold",r["index"]))
        for j,row in enumerate(cell):row["fold"]=j%4
    losses=[]
    for fold in range(4):
        x,y,w=stack([r for r in rows if r["fold"]==fold])
        estimates=[np.zeros_like(y),*[x@v for v in solve([r for r in rows if r["fold"]!=fold],GRID)]]
        losses.append([float(w@np.square(est-y)) for est in estimates])
    loss=np.mean(losses,axis=0)
    ridge=GRID[int(loss[1:].argmin())]
    beta=solve(rows,[ridge])[0]
    rng=np.random.default_rng(38168102)
    replicates=[]
    for _ in range(64):
        boots=[cell[i] for cell in buckets for i in rng.integers(len(cell),size=len(cell))]
        replicates.append(solve(boots,[ridge])[0].tolist())
    league.write_locked(checkpoint(arm),dict(arm=arm,indices=[r["index"] for r in rows],boards=len(rows),
        contrasts=sum(len(r["y"]) for r in rows),width=len(beta),loss=loss.tolist(),fold_losses=losses,
        ridge=ridge,weights=beta.tolist(),bootstrap=replicates))
    print(arm,len(rows),"informative boards",len(beta),"features; zero and minimum CV MSE",loss[0],min(loss[1:]),flush=True)


def fit_group(size):
    arms=ARMS[1:3] if size=="small" else ARMS[3:]
    refs=[Path(__file__),OUT/"protocol.md",OUT/"inputs.json",OUT/"archive-boards.json"]
    refs.extend(study.rootfile(r["index"]) for r in data.read(OUT/"archive-boards.json"))
    if size=="large":
        refs.extend((OUT/"training-boards.json",OUT/"training-counts.json"))
        for r in data.read(OUT/"training-boards.json"):
            refs.append(study.rootfile(r["index"]))
            if r["eligible"]:refs.extend(study.drawpath(r["index"],d) for d in study.TRAIN_DRAWS)
    league.write_locked(OUT/(size+"-fit-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    for arm in arms:fit(arm)


def evaluate_held():
    rows=data.read(OUT/"held-boards.json")
    measured=[]
    for r in rows:
        i=r["index"]
        gains=np.zeros(5);errors=np.zeros(5);decisions=[0]*4;elig=0
        if r["eligible"]:
            b=study.source_board(i)
            packet={k:b[k][0] for k in ("public","latent","prior")}
            valid=np.flatnonzero(packet["prior"]>0)[1:];elig=len(valid)
            records=[data.read(study.drawpath(i,d)) for d in study.HELD_DRAWS]
            assert all(z["digest"]==b["digest"] for z in records)
            scores=np.array([v["scores"][0] for v in records])
            rel=scores-scores[:,:1]
            target=rel.mean(0)
            errors[0]=np.mean(target[valid]**2)
            for j,a in enumerate(ARMS[1:]):
                choice,pred=choose(packet,a);decisions[j]=choice
                gains[j]=target[choice]
                errors[j+1]=np.mean((pred[valid]-target[valid])**2)
            split=[]
            ids=np.r_[0,valid]
            for train in combinations(range(6),3):
                test=sorted(set(range(6))-set(train))
                a=ids[rel[list(train)][:,ids].mean(0).argmax()]
                split.append(rel[test,a].mean())
            gains[-1]=np.mean(split)
        measured.append(dict(index=i,seed=r["seed"],op=r["op"],own=r["own"],foe=r["foe"],lineup=r["lineup"],
            opp_lineup=r["opp_lineup"],seat=r["seat"],sim=r["sim"],eligible=elig,choice=decisions,gain=gains.tolist(),mse=errors.tolist()))
    weights=data.read(league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(1714002);point=np.zeros(5);loss=np.zeros(5);boots=np.zeros((16000,5))
    for op,w in weights.items():
        g=[r for r in measured if r["op"]==op]
        x=np.array([r["gain"] for r in g]);point+=w*x.mean(0)
        boots+=w*x[rng.integers(len(g),size=(len(boots),len(g)))].mean(1)
        e=[r["mse"] for r in g if r["eligible"]]
        assert e
        loss+=w*np.mean(e,axis=0)
    def effect(v,rep):
        return dict(delta=float(v),interval=np.quantile(rep,[.025,.975]).tolist())
    labels=(*ARMS[1:],"future")
    effects={a:effect(point[j],boots[:,j]) for j,a in enumerate(labels)}
    contrasts={labels[a]+"/"+labels[b]:effect(point[a]-point[b],boots[:,a]-boots[:,b])
               for a,b in ((1,0),(3,2),(3,1),(2,0))}
    league.write_locked(OUT/"held.json",dict(rows=measured,effects=effects,contrasts=contrasts,mse=loss.tolist()))
    print("fresh board gains",effects,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("small","large","held"))
    args=parser.parse_args();data.init()
    if args.stage=="held":evaluate_held()
    else:fit_group(args.stage)

