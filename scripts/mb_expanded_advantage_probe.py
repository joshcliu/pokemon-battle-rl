"""Fit paired counterfactual advantages and score public choices on held positions."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import report_mb_expanded_selector_transfer as transfer

model,pilot,c,data,league,s=transfer.model,transfer.pilot,transfer.continuation,transfer.data,transfer.league,transfer.s
NAME="sketch5-mb-expanded-advantage"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
GRID=(.0001,.001,.01,.1,1.)


def inputs():
    cfg=data.read(model.OUT/"inputs.json")
    groups=[]
    for row in cfg["training"]:
        i=row["index"]
        b=data.load_gzip(model.rootfile(i))
        q=np.mean([data.read(model.drawpath(i,d))["scores"] for d in model.DRAWS],axis=0)
        x,y,weight=[],[],[]
        eligible=[(j,np.flatnonzero(pr[1:]>0)+1) for j,pr in enumerate(b["prior"]) if (pr[1:]>0).any()]
        for j,choices in eligible:
            for a in choices:
                x.append(b["features"][j,a])
                y.append(q[j,a]-q[j,0])
                weight.append(1/(len(eligible)*len(choices)))
        groups.append(dict(index=i,seed=row["seed"],op=row["op"],x=np.array(x),y=np.array(y),w=np.array(weight)))
    return groups


def design(groups):
    weights=data.read(league.OUT/"weights.json")["weights"]
    parts=[]
    for op,w in weights.items():
        cells=[r for r in groups if r["op"]==op and len(r["y"])]
        for r in cells:
            parts.append((r["x"],r["y"],w*r["w"]/len(cells)))
    return tuple(np.concatenate(z) for z in zip(*parts,strict=True))


def solve(groups, penalties):
    x,y,w=design(groups)
    scale=np.sqrt(w@x.astype(float)**2).clip(.001)
    u=x/scale
    gram=(u.T*w)@u
    xy=u.T@(w*y)
    return [np.linalg.solve(gram+a*np.eye(gram.shape[0]),xy)/scale for a in penalties]


def fit():
    groups=inputs()
    buckets=[[r for r in groups if r["seed"]==k and r["op"]==op] for k in data.SEEDS for op in league.OPPONENTS]
    for cell in buckets:
        cell.sort(key=lambda r:s.digest("paired-advantage-fold",r["index"]))
        for j,r in enumerate(cell):
            r["fold"]=j%4
    errs=[]
    for fold in range(4):
        train=[r for r in groups if r["fold"]!=fold]
        val=[r for r in groups if r["fold"]==fold]
        x,y,w=design(val)
        estimates=[np.zeros_like(y),*[x@b for b in solve(train,GRID)]]
        errs.append([float(w@((z-y)**2)) for z in estimates])
    loss=np.mean(errs,axis=0)
    best=GRID[int(loss[1:].argmin())]
    rng=np.random.default_rng(846180)
    final=solve(groups,[best])[0]
    reps=[]
    for _ in range(128):
        sample=[cell[i] for cell in buckets for i in rng.integers(len(cell),size=len(cell))]
        reps.append(solve(sample,[best])[0].tolist())
    refs=[Path(__file__),OUT/"protocol.md",model.OUT/"inputs.json",
          *[model.rootfile(r["index"]) for r in groups],
          *[model.drawpath(r["index"],d) for r in groups for d in model.DRAWS]]
    league.write_locked(OUT/"model.json",dict(fit=[r["index"] for r in groups],penalties=GRID,
        fold_mse=errs,mse=loss.tolist(),penalty=best,coef=final.tolist(),replicates=reps,
        hashes={str(z.relative_to(data.ROOT)):league.v1.filehash(z) for z in refs}))


def measure(row):
    i=row["index"];dest=RUN/"boards"/f"{i}.json"
    net=data.read(OUT/"model.json")
    observed={}
    original=model.observe
    def capture(*args,**kwargs):
        a,packet=original(*args,**kwargs)
        observed.update(packet)
        return a,packet
    # Reuse the audited native-board restoration and intercept its report write.
    with patch.object(model,"observe",capture),patch.object(league,"write_locked",lambda path,value:None):
        transfer.root(row)
    x=observed["features"].astype(float)
    qr=x@np.asarray(net["coef"])
    se=(x@np.asarray(net["replicates"]).T).std(axis=1,ddof=1)
    valid=observed["prior"]>0
    choices=[int(np.where(valid,score,-np.inf).argmax()) for score in (qr,qr-se)]
    gain=[]
    for f in (pilot.drawpath,c.path):
        outcome=c.scores([data.read(f(i,d)) for d in pilot.DRAWS]).mean(0)
        gain.append((outcome[choices]-outcome[0]).tolist())
    league.write_locked(dest,dict(index=i,seed=row["seed"],op=row["op"],own=row["own"],foe=row["foe"],
        lineup=row["lineup"],opp_lineup=row["opp_lineup"],actions=observed["actions"],
        predicted=qr.tolist(),errors=se.tolist(),choice=choices,gain=gain))


def evaluate():
    net=data.read(OUT/"model.json")
    assert all(league.v1.filehash(data.ROOT/key)==h for key,h in net["hashes"].items())
    rows=data.read(pilot.OUT/"inputs.json")["fixtures"]
    fitrows=data.read(model.OUT/"inputs.json")["training"]
    pairs={tuple(sorted((r["own"],r["foe"]))) for r in fitrows}
    assert all(r["index"] not in net["fit"] and tuple(sorted((r["own"],r["foe"]))) not in pairs for r in rows)
    s.old.exp.pool(measure,[r for r in rows if not (RUN/"boards"/f"{r['index']}.json").exists()],16)
    records=[data.read(RUN/"boards"/f"{r['index']}.json") for r in rows]
    means=np.zeros((2,2));bs=np.zeros((16000,2,2));rng=np.random.default_rng(881746)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.array([r["gain"] for r in records if r["op"]==op])
        means+=w*x.mean(0);bs+=w*x[rng.integers(len(x),size=(len(bs),len(x)))].mean(1)
    effects=[[dict(delta=means[t,j],interval=np.quantile(bs[:,t,j],[.025,.975]).tolist()) for j in range(2)] for t in range(2)]
    league.write_locked(OUT/"effects.json",dict(boards=records,effects=effects))
    mse=net["mse"]
    md=["# Learning to predict a move’s advantage over search", "",
        f"On the 128 fitting positions, four-fold board-held-out mean squared error was {mse[0]:.5f} for predicting zero advantage and {min(mse[1:]):.5f} for the selected public ridge critic. The coefficient was {net['penalty']}. The folds share rosters, and model selection uses only those fitting positions.", "",
        "| Public decision rule | Changes / 80 | Sampled continuation, gain [95%] | Greedy continuation, gain [95%] |","|---|---:|---:|---:|"]
    for j,title in enumerate(("Highest predicted advantage","Highest advantage minus one bootstrap standard error")):
        changed=sum(r["choice"][j]!=0 for r in records)
        md.append(f"| {title} | {changed} | {pilot.display(effects[0][j])} pp | {pilot.display(effects[1][j])} pp |")
    md+=["", "Both rules use the existing public features and apply once at the same held position. These 80 positions motivated the expanded menu. This diagnostic cannot promote a policy to the official benchmark.", "",
         "[Protocol](protocol.md) · [Individual boards and predictions](effects.json) · [Registered public policy evaluation](../"+model.NAME+"/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("fit","evaluate"))
    args=parser.parse_args();data.init()
    (fit if args.stage=="fit" else evaluate)()

