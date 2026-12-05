"""At equal measured-game budgets, compare more boards with more draws per board."""
from collections import defaultdict
from pathlib import Path

import numpy as np

import train_mb_crossed_allies as fit

study=fit.study
data=study.data
ARMS=("fewer_boards_eight_draws","more_boards_four_draws")


def evaluate(rows,models):
    records=[]
    for r in rows:
        s,b=r["seed"],r["board"]
        x=fit.design(b["embeddings"][s],b["orders"],b["scores"])
        p=[fit.choice(x,np.asarray(b["scores"]),models[s],j) for j in (False,True)]
        y=r["outcomes"].mean(0)
        records.append(y[p]-y[0])
    return np.asarray(records)


def main():
    data.init()
    rows=fit.dataset()
    train=[r for r in rows if not r["validation"]];hold=[r for r in rows if r["validation"]]
    assert len(train)==174 and len(hold)==70
    total=len(train)//2
    budgets=[total*8*4,len(train)*4*4]
    assert budgets[0]==budgets[1]
    runs=[];allocations=[]
    for trial in range(8):
        rng=np.random.default_rng(79206000+trial)
        groups=defaultdict(list)
        for i,row in enumerate(train):groups[row["op"]].append(i)
        # Proportional allocation across both champions with an exact total board budget.
        first,second=study.league.OPPONENTS[-2:]
        n=int(round(total*len(groups[first])/len(train)))
        chosen=list(rng.choice(groups[first],n,replace=False))+list(rng.choice(groups[second],total-n,replace=False))
        halves=[np.sort(rng.choice(8,size=4,replace=False)) for _ in train]
        candidates=[[train[i] for i in chosen],
                    [dict(r,outcomes=r["outcomes"][ix]) for r,ix in zip(train,halves,strict=True)]]
        runs.append([evaluate(hold,{s:fit.train(panel,s) for s in data.SEEDS}) for panel in candidates])
        allocations.append(dict(rep=trial,small=[[train[i]["index"],train[i]["key"]] for i in chosen],
                                draws= [v.tolist() for v in halves]))
    result=np.asarray(runs).mean(0)  # allocation uncertainty averaged, fixed validation fixtures
    point=np.zeros((2,2));boot=np.zeros((12000,2,2));rng=np.random.default_rng(79206008)
    for op in study.league.OPPONENTS[-2:]:
        groups=defaultdict(list)
        for i,r in enumerate(hold):
            if r["op"]==op:groups[r["index"]].append(i)
        z=np.stack([result[:,ix,:].mean(1) for ix in groups.values()])
        point+=.5*z.mean(0);boot+=.5*z[rng.integers(len(z),size=(len(boot),len(z)))].mean(1)
    delta=point[1]-point[0]
    ci=np.quantile(boot[:,1]-boot[:,0],[.025,.975],axis=0).T
    out=dict(budget_per_allocation=budgets[0],allocations=8,validation_boards=len(hold),
             effects={a:p.tolist() for a,p in zip(ARMS,point,strict=True)},
             more_minus_fewer={a:dict(delta=delta[j],fixture_95=ci[j].tolist()) for j,a in enumerate(study.ARMS)},
             assignments=allocations,code=study.league.v1.filehash(Path(__file__)),
             interpretation="Retrospective allocation diagnostic. Effects are held-out branch-win changes for additive and interacting heads. The interval resamples validation matchups conditional on the eight training allocations.")
    study.league.write_locked(study.OUT/"allocation.json",out)
    print({k:v for k,v in out.items() if k!="assignments"},flush=True)


if __name__=="__main__":main()

