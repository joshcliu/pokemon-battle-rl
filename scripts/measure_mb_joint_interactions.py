"""Compare independent-slot and whole-pair action selection on independent terminal draws."""
import gzip
import json
import pickle
from collections import Counter

import numpy as np
import mb_reliable_pair_credit as early
import measure_mb_continuation_credit as full


def selected(y):
    total=y.sum(0)
    # Four orders: (A,B), (a,B), (A,b), (a,b). Each change must be a strict marginal gain.
    left=int(total[1]+total[3] > total[0]+total[2])
    right=int(total[2]+total[3] > total[0]+total[1])
    return left + 2*right,int(total.argmax())


def effect(d,weighted):
    rows=[]
    for src in d:
        y=src["outcomes"]
        a,b=np.split(y,2)
        delta=np.zeros(3)
        changed=0
        for train,test in ((a,b),(b,a)):
            additive,joint=selected(train)
            score=test.mean(0)
            delta+=[score[additive]-score[0],score[joint]-score[0],score[joint]-score[additive]]
            changed+=int(joint!=additive)
        rows.append(dict(sim=src["sim"],op=src["op"],delta=delta/2,different=changed/2))
    weights=json.loads((full.league.OUT/"weights.json").read_text())["weights"] if weighted else {"all":1.}
    rng=np.random.default_rng(672934)
    mean=np.zeros(3);boot=np.zeros((20000,3))
    for op,w in weights.items():
        rr=[r for r in rows if not weighted or r["op"]==op]
        stats={}
        for r in rr:
            sums,n=stats.get(r["sim"],(np.zeros(3),0))
            stats[r["sim"]]=(sums+r["delta"],n+1)
        totals=np.stack([s for s,n in stats.values()])
        lens=np.array([n for s,n in stats.values()])
        ix=rng.integers(len(lens),size=(len(boot),len(lens)))
        boot+=w*totals[ix].sum(1)/lens[ix].sum(1)[:,None]
        mean+=w*totals.sum(0)/lens.sum()
    return dict(positions=len(rows),fixtures=len({r["sim"] for r in rows}),draws_per_order=len(d[0]["outcomes"]),
        fraction_selections_different=float(np.mean([r["different"] for r in rows])),
        effects={k:dict(mean=float(mean[i]),paired_95=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,k in
                 enumerate(("additive_vs_parent","joint_vs_parent","joint_vs_additive"))})


def main():
    early_rows=[]
    for i in range(early.GAMES):
        with gzip.open(early.path(i),"rb") as stream:g=pickle.load(stream)
        for root in g["rows"]:
            a=root["actions"]
            y=(root["outcomes"][:,:,0]+1)/2
            if y.shape!=(24,4) or not np.isfinite(y).all():continue
            assert a[0,0]==a[2,0] and a[0,1]==a[1,1] and a[1,0]==a[3,0] and a[2,1]==a[3,1]
            early_rows.append(dict(sim=g["sim"],op=g["op"],outcomes=y))
    deployed=json.loads((full.OUT/"transfer.json").read_text())
    actual=[dict(sim=r["sim"],op=r["opponent"],outcomes=np.array(r["deployed"])) for r in deployed["records"]]
    result=dict(cheap_heuristic=effect(early_rows,False),deployed=effect(actual,True),method="On one half of the draws, pick each slot independently by its mean across both partner choices or pick the highest observed joint-order return. Measure both choices on the other half, swap halves and average. Strict marginal gains and stable whole-pair ties favor earlier commands. Training-roster diagnostics. The cheap analysis weights positions equally and clusters fixtures. The six-draw deployed analysis weights frozen opponents and resamples whole fixtures within opponent.")
    full.league.v1.save(full.OUT/"additive-vs-joint.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()

