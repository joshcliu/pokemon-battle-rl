"""Compare model rankings to an independent terminal-rollout teacher at identical label precision."""
import itertools
from collections import defaultdict

import numpy as np
import torch
import train_mb_tactical_effects as t


def accuracy(score,outcome):
    a,b=np.triu_indices(4,1)
    y=np.sign(outcome[a]-outcome[b])
    p=np.sign(score[a]-score[b])
    ok=y!=0
    if not ok.any():return None
    return float(np.mean((p[ok]==y[ok])+.5*(p[ok]==0)))


@torch.no_grad()
def main():
    t.init()
    records,_,tensors,_,_=t.load_data()
    key_to_position={(r["group"][1],r["split"]):i for i,r in enumerate(records) if r["valid"] and "auth" in r}
    results=defaultdict(list)
    for (source,index,root),(y,split) in t.data.lookup().items():
        if split=="fit":continue
        i=key_to_position[index,split]
        r=records[i]
        assert np.allclose(y.mean(0),r["auth"])
        q={}
        for arm in t.ARMS:
            values=[]
            for seed in t.SEEDS:
                m,_=t.trained(seed,arm)
                out=m(tensors[0][i,:4],tensors[1][i,:4])
                values.append((out[:,0]+out[:,1]).numpy())
            q[arm]=values
        estimates=defaultdict(list)
        for choose in itertools.combinations(range(4),2):
            withheld=[n for n in range(4) if n not in choose]
            teach=y[list(choose)].mean(0)
            test=y[withheld].mean(0)
            teacher=accuracy(teach,test)
            if teacher is None:continue
            estimates["independent_two_draw_teacher"].append(teacher)
            for arm in t.ARMS:
                estimates[arm].append(np.mean([accuracy(s,test) for s in q[arm]]))
        results[split].append(dict(sim=r["sim"],op=r["op"],scores={k:float(np.mean(v)) for k,v in estimates.items()}))
    weights=t.json.loads((t.league.OUT/"weights.json").read_text())["weights"]
    summary={}
    for panel,rows in results.items():
        rng=np.random.default_rng(79206179)
        keys=["independent_two_draw_teacher",*t.ARMS]
        mean=np.zeros(3)
        boot=np.zeros((20000,3))
        counts={}
        for op,w in weights.items():
            samples=[r["scores"] for r in rows if r["op"]==op and r["scores"]]
            counts[op]=len(samples)
            if not samples:continue
            vals=np.array([[r[k] for k in keys] for r in samples])
            mean+=w*vals.mean(0)
            boot+=w*vals[rng.choice(len(vals),(len(boot),len(vals)))].mean(1)
        covered=sum(weights[op] for op,n in counts.items() if n)
        mean/=covered
        boot/=covered
        summary[panel]=dict(positions=len(rows),with_strict_comparisons=counts,
            rankings=dict(zip(keys,mean.tolist(),strict=True)),teacher_minus_effects=float(mean[0]-mean[2]),
            paired_95=np.quantile(boot[:,0]-boot[:,2],[.025,.975]).tolist(),rows=rows)
    t.data.league.v1.save(t.data.OUT/"label-noise.json",summary)
    print({p:(v["rankings"],v["paired_95"]) for p,v in summary.items()},flush=True)


if __name__=="__main__":main()

