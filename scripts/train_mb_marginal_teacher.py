"""Fine-tune the matched joint transformer with one intervention on fitting targets."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import analyze_mb_joint_identifiability as ident
import train_mb_visited_transformer as parent

data=parent.data
NAME="sketch5-mb-marginal-teacher"
OUT=data.league.ROOT/"results"/NAME
RUN=data.league.ROOT/"runs"/NAME
ARM="marginalteacher"
ORIGINAL_OBJECTIVE=parent.objective


def checkpoint(seed,arm=ARM):
    assert arm==ARM
    return RUN/"models"/f"{arm}-{seed}.pt"


def projected_objective(model,bank,indices):
    return ORIGINAL_OBJECTIVE(model,{**bank,"target":bank["pooled_training_target"]},indices)


def fit(seed):
    recs=[data.load_root(f["spec"][0]) for f in data.pick_fixtures()]
    banks={s:parent.pack(recs,s,seed) for s in data.PATHS}
    b=banks["searched"]
    pooled=b["target"].clone()
    changed=0
    for i,r in enumerate(recs):
        if r["validation"]:
            continue
        n=r["width"];raw=b["target"][i,:n].numpy()
        p,_,_=ident.design(r["paths"]["searched"]["actions"])
        y=p@raw
        changed+=int(np.max(np.abs(y-raw))>1e-6)
        assert np.isclose(y.mean(),raw.mean(),atol=1e-6)
        pooled[i,:n]=torch.as_tensor(y,dtype=pooled.dtype)
    assert 0<changed<=192
    b["pooled_training_target"]=pooled
    with patch.dict(parent.SOURCE,{ARM:"searched"}),patch.object(parent,"checkpoint",checkpoint),patch.object(data,"OUT",OUT),patch.object(parent,"objective",projected_objective):
        parent.fit(recs,banks,ARM,seed)
    data.league.v1.save(OUT/f"targets-{seed}.json",dict(fixture_count=192,changed_fitting_targets=changed,
        raw_range=[float(b["target"].min()),float(b["target"].max())],projected_range=[float(pooled.min()),float(pooled.max())]))


def policy(seed,own,foe,kind):
    with patch.object(parent,"checkpoint",checkpoint):
        return parent.policy(seed,own,foe,kind,ARM)


def validation():
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    outputs={}
    for source in data.PATHS:
        both=[]
        for seed in data.SEEDS:
            a=data.read(data.OUT/f"visitedtransformer-{seed}.json")["validation"][source]
            b=data.read(OUT/f"{ARM}-{seed}.json")["validation"][source]
            assert len(a)==len(b)==40 and all(x["sim"]==y["sim"] for x,y in zip(a,b,strict=True))
            both.append([(x["op"],x["searched"]["delta"],y["searched"]["delta"]) for x,y in zip(a,b,strict=True)])
        rng=np.random.default_rng(8613563);total=np.zeros(3);boot=np.zeros((20000,3))
        for op,w in weights.items():
            selected=[i for i,r in enumerate(both[0]) if r[0]==op]
            means=np.array([[r[i][1:] for i in selected] for r in both]).mean(0)
            values=np.column_stack((means,means[:,1]-means[:,0]))
            total+=w*values.mean(0)
            boot+=w*values[rng.integers(0,len(values),(len(boot),len(values)))].mean(1)
        outputs[source]={n:dict(estimate=float(total[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
                         for j,n in enumerate(("raw","pooled","pooled_minus_raw"))}
    data.league.v1.save(OUT/"validation.json",outputs)
    print(outputs,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("fit","validation"))
    ap.add_argument("--seed",type=int,choices=data.SEEDS)
    args=ap.parse_args()
    data.probe.init()
    files=[Path(__file__),Path(ident.__file__),Path(parent.__file__),OUT/"protocol.md",data.OUT/"data.json",data.OUT/"fit-inputs.json"]
    data.league.write_locked(OUT/"inputs.json",{str(p.relative_to(data.league.ROOT)):data.league.v1.filehash(p) for p in files})
    if args.stage=="fit":
        assert args.seed in data.SEEDS
        fit(args.seed)
    else:
        validation()

