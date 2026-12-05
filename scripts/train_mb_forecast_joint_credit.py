"""Use full-information advantages for the four allied commands measured on each board."""
import argparse
from collections import defaultdict

import numpy as np
import torch

import mb_forecast_joint_credit as study

exp, data, league = study.exp, study.data, study.league
TEMP = exp.TEMP
BOUND = 1.5


def records():
    bank = data.read(exp.actor.breadth.base.source.OUT / "natural.json")["outcomes"]
    rows = []
    for f in data.read(exp.actor.study.OUT / "matrix.json"):
        if not f["boards"]:
            continue
        root = exp.actor.study.root(f["index"])
        observed = data.load_gzip(study.rootfile(f["index"]))
        for key, board in root["boards"].items():
            scores = np.array(board["scores"])
            y = np.array(bank[f"{f['index']}-{key}"])
            assert y.shape == (8,4) and np.isin(y,[0,.5,1]).all() and scores.argmax() == 0
            rows.append(dict(index=f["index"],key=key,op=f["op"],seed=f["seed"],held=f["validation"],
                             base=(scores-scores.max())/TEMP,X=observed[key],q=y.mean(0),
                             own=root["own"],foe=root["foe"],lineup=root["lineup"],opp_lineup=root["opp_lineup"]))
    return rows


def fitting_weights(rows,seed):
    groups = defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        groups[r["op"]][r["index"]].append(i)
    rng = np.random.default_rng(1812111+seed)
    w = np.zeros(len(rows))
    for matches in groups.values():
        ids = sorted(matches)
        for idx in rng.choice(ids,len(ids),replace=True):
            group = matches[idx]
            w[group] += 1./(len(groups)*len(ids)*len(group))
    np.testing.assert_allclose(w.sum(),1.)
    return torch.as_tensor(w,dtype=torch.float64)


def features(r,arm,width):
    return np.zeros((4,width)) if r["X"] is None else r["X"][arm]


def fit():
    rows = [r for r in records() if not r["held"]]
    assert len(rows)==155
    width = next(r["X"][study.ARMS[0]].shape[1] for r in rows if r["X"] is not None)
    base = torch.as_tensor(np.stack([r["base"] for r in rows]))
    old = base.softmax(1)
    win = torch.as_tensor(np.stack([r["q"] for r in rows]))
    advantage = win - (old*win).sum(1,keepdim=True)
    for seed in data.SEEDS:
        w = fitting_weights(rows,seed)
        for arm in study.ARMS:
            x = torch.as_tensor(np.stack([features(r,arm,width) for r in rows]),dtype=torch.float64)
            x = x - x.mean(1,keepdim=True)
            scale = (w[:,None,None]*x.square()).sum(0).mean(0).sqrt().clamp_min(.1)
            x = x / scale
            effect = torch.zeros(width,dtype=torch.float64,requires_grad=True)
            optim = torch.optim.Adam([effect],lr=.02)
            for step in range(120):
                delta = BOUND * (x @ effect / BOUND).tanh()
                logp = (base+delta).log_softmax(1)
                ratio = (logp-base.log_softmax(1)).exp()
                surrogate = torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)
                kl = (old*(base.log_softmax(1)-logp)).sum(1)
                loss = -(w*(old*surrogate).sum(1)).sum() + .04*(w*kl).sum() + .015*effect.square().sum()
                optim.zero_grad();loss.backward();optim.step()
            league.write_locked(study.OUT/"models"/f"{arm}-{seed}.json",dict(seed=seed, arm=arm,
                     fitting_positions=len(rows), positions_with_positive_weight=int((w>0).sum()), steps=120, bound=BOUND,
                     coefficient=(effect.detach()/scale).tolist(),trust_penalty=.04,ridge=.015,
                     weights=[dict(index=r["index"],key=r["key"],weight=float(v)) for r,v in zip(rows,w,strict=True)]))


def logits(base,x,model):
    if x is None:
        return base
    centered = x - x.mean(0,keepdims=True)
    change = centered @ np.asarray(model["coefficient"])
    return base + model["bound"] * np.tanh(change / model["bound"])


def validation():
    rows = [r for r in records() if r["held"]]
    assert len(rows)==64
    cases = []
    for r in rows:
        base=r["base"]
        p0=torch.from_numpy(base).softmax(0).numpy()
        stats={}
        for arm in study.ARMS:
            m=data.read(study.OUT/"models"/f"{arm}-{r['seed']}.json")
            x=None if r["X"] is None else r["X"][arm]
            p=torch.from_numpy(logits(base,x,m)).softmax(0).numpy()
            k=int(p.argmax())
            stats[arm]=dict(choice=k,distribution=p.tolist(),sampled=float((p-p0)@r["q"]),
                            greedy=float(r["q"][k]-r["q"][0]),changed=float(k!=0))
        cases.append(dict(**{k:v for k,v in r.items() if k not in ("X","q","base")},
                          q=r["q"].tolist(),incumbent=p0.tolist(),arms=stats))
    comparisons={}
    for arm in study.ARMS:
        comparisons[arm]=dict(zip(("sampled","greedy","changed"),study.tactics.paired([
            dict(index=r["index"],op=r["op"],v=[r["arms"][arm][k] for k in ("sampled","greedy","changed")]) for r in cases]),strict=True))
    league.write_locked(study.OUT/"branches.json",dict(positions=len(cases),metrics=comparisons,cases=cases))
    print(comparisons,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","validation"))
    a=p.parse_args();data.init()
    (fit if a.stage=="fit" else validation)()

