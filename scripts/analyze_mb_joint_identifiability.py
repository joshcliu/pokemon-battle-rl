"""Measure which ally interactions can actually be identified in an eight-command shortlist."""
import argparse
from itertools import combinations

import numpy as np

import mb_visited_transformer_data as data


def design(actions):
    left, right = np.asarray(actions).T
    x = np.column_stack((left[:, None] == np.unique(left), right[:, None] == np.unique(right))).astype(float)
    projection = x @ np.linalg.pinv(x)
    dimensions = len(actions)-np.linalg.matrix_rank(x)
    edges = {tuple(action):i for i,action in enumerate(actions)}
    assert len(edges)==len(actions)
    rectangles=[]
    for a,b in combinations(np.unique(left),2):
        for c,d in combinations(np.unique(right),2):
            square=((a,c),(a,d),(b,c),(b,d))
            if all(edge in edges for edge in square):
                rectangles.append([edges[e] for e in square])
    return projection, int(dimensions), rectangles


def diagnostics(actions, scores, outcomes):
    proj, dim, rects=design(actions)
    rank=np.argsort(-scores,kind="stable")
    parent=int(rank[0])
    def best(x):
        # A numerical tolerance retains exact ties under the additive projection.
        return int(rank[np.flatnonzero(x[rank] >= x.max()-1e-9)[0]])
    folds=[]
    reversal=repeat=0
    for learn in combinations(range(4),2):
        test=[k for k in range(4) if k not in learn]
        train_y=outcomes[list(learn)].mean(0)
        test_y=outcomes[test].mean(0)
        a,b=proj@train_y,proj@test_y
        residual=train_y-a
        other_residual=test_y-b
        free_pick,add_pick=best(train_y),best(a)
        if not dim:
            assert free_pick==add_pick and np.max(np.abs(residual))<1e-8
        folds.append([test_y[free_pick]-test_y[parent],test_y[add_pick]-test_y[parent],
                      test_y[free_pick]-test_y[add_pick],float(free_pick!=add_pick),
                      residual@other_residual/len(actions)])
        for rect in rects:
            def contrasts(y):
                mat=y[rect].reshape(2,2)
                return ((mat[0]-mat[1]),(mat[:,0]-mat[:,1]))
            for one,two in zip(contrasts(train_y),contrasts(test_y),strict=True):
                if one[0]*one[1]<0:
                    reversal+=1
                    repeat+=int((one*two>0).all())
    return dict(metrics=np.mean(folds,axis=0).tolist(), reversal_folds=reversal, repeat_folds=repeat)


def main(structure_only):
    records=[data.load_root(r["spec"][0]) for r in data.pick_fixtures()]
    names=("unrestricted_gain","additive_gain","unrestricted_minus_additive","changed","repeatable_interaction_variance")
    rows=[]
    for r in records:
        row={k:r[k] for k in ("index","sim","op","own","foe","validation","same")}
        for source in data.PATHS:
            p=r["paths"][source]
            _,dim,rects=design(p["actions"])
            res=dict(dimensions=dim,rectangles=len(rects),commands=p["orders"])
            if not structure_only and r["validation"]:
                scores=np.array([[data.ending(r,source,d,c) for c in range(r["width"])] for d in range(data.DRAWS)])
                res.update(diagnostics(p["actions"],p["base"],scores))
            row[source]=res
        rows.append(row)
    counts={}
    for partition,flag in (("fit",False),("validation",True)):
        for source in data.PATHS:
            group=[r[source] for r in rows if r["validation"]==flag]
            counts[partition+"_"+source]=dict(positions=len(group),positions_with_cycles=sum(r["dimensions"]>0 for r in group),
                independent_contrasts=sum(r["dimensions"] for r in group),positions_with_rectangles=sum(r["rectangles"]>0 for r in group),
                rectangles=sum(r["rectangles"] for r in group))
    result=dict(counts=counts,fixtures=rows)
    if not structure_only:
        weights=data.read(data.league.OUT/"weights.json")["weights"]
        metrics={}
        rng=np.random.default_rng(7800315)
        for source in data.PATHS:
            estimate=np.zeros(len(names));reps=np.zeros((20000,len(names)))
            for op,w in weights.items():
                nums=np.array([r[source]["metrics"] for r in rows if r["validation"] and r["op"]==op])
                estimate+=w*nums.mean(0)
                reps+=w*nums[rng.integers(0,len(nums),(len(reps),len(nums)))].mean(1)
            metrics[source]={n:dict(estimate=float(estimate[j]),paired_95=np.quantile(reps[:,j],[.025,.975]).tolist())
                             for j,n in enumerate(names)}
            metrics[source]["same_direction_reversal_folds"]={
                k:sum(r[source][k] for r in rows if r["validation"]) for k in ("reversal_folds","repeat_folds")}
        result["metrics"]=metrics
    file="interaction-structure.json" if structure_only else "interaction-transfer.json"
    data.league.v1.save(data.OUT/file,result)
    print(counts,flush=True)
    if not structure_only:print(metrics,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--structure-only",action="store_true")
    main(ap.parse_args().structure_only)

