"""Measure the roster-order intervention after applying the deployed learned reply adjustment."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_roster_order_forecast as study

data, league = study.data, study.league


def dest(r, rep):
    return study.RUN / "adjusted" / f"{r['index']}-{rep}.json"


@functools.lru_cache(maxsize=4)
def parameters(seed):
    checkpoint = data.read(study.response.checkpoint(seed))
    return [torch.as_tensor(checkpoint[name][field], dtype=torch.float32) for name in ("hidden","output") for field in ("weight","bias")] + [checkpoint["temperature"]]


def measure(seed, row, base, alt):
    ids = torch.from_numpy(row["ids"]).long()
    valid = ids >= 0
    gather = ids.clamp_min(0)
    original, alternate = base.gather(2, gather), alt.gather(2, gather)
    torch.testing.assert_close(original[valid].half(),torch.from_numpy(row["prior"])[valid],rtol=0,atol=0)
    wh,bh,wo,bo,temp = parameters(seed)
    features = torch.from_numpy(row["features"]).float()
    bias = (((features @ wh.T + bh).tanh() @ wo.T + bo).squeeze(-1)).clamp(-8,8)
    logits = torch.stack((temp*original + bias, temp*alternate + bias))
    p = study.response.dense_probs(logits, ids[None].expand(2,-1,-1,-1)).reshape(2,-1)
    target = row["target"]
    code = 47*target[0]+target[1] if min(target)>=0 else -1
    ok = code>=0 and bool(p[0,code]>0)
    assert not ok or p[1,code]>0
    first = p.argmax(1)
    return dict(supported=ok, loss=(-p[:,code].clamp_min(1.e-20).log()).tolist() if ok else [0.,0.],
                correct=(first==code).int().tolist(),changed=int(first[0]!=first[1]))


def replay(task):
    seed=task[0]["seed"]
    with patch.object(study,"measure",lambda r,a,b:measure(seed,r,a,b)), patch.object(study,"dest",dest):
        study.replay(task)


def report(games):
    rng=np.random.default_rng(5715502)
    mean=np.zeros(4);boot=np.zeros((20000,4));by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[g for g in games if g["op"]==op]
        groups=[]
        for i in sorted({g["index"] for g in group}):
            rows=[r for g in group if g["index"]==i for r in g["rows"]]
            groups.append(np.sum([r["loss"]+r["correct"]+[int(r["supported"]),1] for r in rows],0))
        counts=np.array(groups)
        def stat(x):
            return x[...,:4]/x[...,[4,4,5,5]]
        by[op]=stat(counts.sum(0)).tolist()
        mean+=w*np.array(by[op])
        boot+=w*stat(counts[rng.integers(len(counts),size=(len(boot),len(counts)))].sum(1))
    ci=np.quantile(boot[:,[1,3]]-boot[:,[0,2]],[.025,.975],axis=0).T
    rows=[r for g in games for r in g["rows"]]
    league.write_locked(study.OUT/"adjusted-forecast.json",dict(by_opponent=by,metrics=mean.tolist(),intervals=ci.tolist(),
                     positions=len(rows),supported=sum(r["supported"] for r in rows),changed=sum(r["changed"] for r in rows)))
    md=["# Opponent forecasts with the deployed reply adjustment","",
        f"The same {len(rows)} decisions from 128 archived validation games were scored using the learned reply adjustment for each fixture's assigned seed. All eight legal public worlds are fixed, and neither forecast changes the trajectory.", "",
        "| Input to the learned correction | Supported negative log likelihood ↓ | Exact joint order, all decisions |",
        "|---|---:|---:|", f"| Alphabetical slots | {mean[0]:.3f} | {mean[2]:.2%} |",
        f"| Six public roster encodings | {mean[1]:.3f} | {mean[3]:.2%} |", "",
        f"The change in exact prediction was {100*(mean[3]-mean[2]):+.2f} points [{100*ci[1,0]:+.2f}, {100*ci[1,1]:+.2f}]. The likelihood change was {mean[1]-mean[0]:+.3f} [{ci[0,0]:+.3f}, {ci[0,1]:+.3f}]. Intervals resample the two trajectories of a fixture together within opponent.", "",
        "[Raw policy diagnostic](README.md) · [Matched full games](full-games.md) · [Team and seed matrix](team-matrix.json) · [Results by opponent](adjusted-forecast.json)"]
    (study.OUT/"adjusted-forecast.md").write_text("\n".join(md)+"\n")
    print(mean.tolist(),ci.tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=12);a=p.parse_args()
    data.init()
    fixtures=data.read(study.OUT/"inputs-v2.json")["fixtures"]
    refs=[Path(__file__),study.OUT/"inputs-v2.json",study.OUT/"game-lock.json",*[study.response.checkpoint(s) for s in data.SEEDS]]
    league.write_locked(study.OUT/"adjusted-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    tasks=[(r,j) for r in fixtures for j in range(2)]
    study.wide.exp.pool(replay,[t for t in tasks if not dest(*t).exists()],a.jobs)
    report([data.read(dest(*t)) for t in tasks])

