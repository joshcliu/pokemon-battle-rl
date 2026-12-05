"""Fit two joint-order policies to observed action differences on the same native board."""
import argparse
from functools import lru_cache

import numpy as np
import torch
from torch import nn

import mb_terminal_override as study

s,data,league = study.s,study.data,study.league
OUT,RUN = study.OUT,study.RUN


class Override(nn.Module):
    def __init__(self,seed,deep):
        super().__init__()
        self.public = nn.Linear(20,1)
        nn.init.zeros_(self.public.weight)
        nn.init.zeros_(self.public.bias)
        self.register_buffer("center",torch.zeros(20))
        self.register_buffer("scale",torch.ones(20))
        self.core = s.actor.load(seed,s.original.fit.TARGET,s.actor.UPDATES) if deep else None

    def forward(self,rows):
        x = torch.from_numpy(np.stack([r["features"] for r in rows]))
        logit = self.public(((x-self.center)/self.scale).clamp(-5,5)).flatten()
        if self.core is not None:
            raw = self.core([r["frame"] for r in rows])[0]
            original = torch.from_numpy(np.stack([r["original"] for r in rows]))
            delta = raw-original
            logit = logit+delta[:,1]-delta[:,0]
        return logit


def pack(example,k):
    p = example["public"]
    f = example["frame"]
    return dict(features=np.concatenate((p[0],p[k]-p[0])).astype(np.float32),
                frame={a:(v if a=="obs" else v[[0,k]]) for a,v in f.items()},
                original=example["frozen"][[0,k]].copy())


def path(seed,arm):
    return RUN/"models"/f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def frozen(seed,arm):
    ck = torch.load(path(seed,arm),map_location="cpu",weights_only=True)
    assert (ck["seed"],ck["arm"])==(seed,arm)
    net = Override(seed,arm==study.DEEP)
    net.load_state_dict(ck["state"])
    return net.eval().requires_grad_(False)


def fit(seed):
    boards = [r for r in data.read(OUT/"boards.json") if r["board"] and not r["validation"]]
    returns = {(r["index"],r["draw"]):r for r in data.read(OUT/"returns.json")["rows"]}
    rows,targets = [],[]
    for r in boards:
        b = data.load_gzip(study.rootfile(r["index"]))["board"]
        rows.append(pack(b["example"],b["challenger"]))
        q = np.array([returns[r["index"],d]["scores"] for d in range(4)]).mean(0)
        targets.append(q[1]-q[0])
    ids = torch.arange(len(rows))
    target = torch.tensor(targets,dtype=torch.float32)
    gen = np.random.default_rng(345230+seed)
    w = gen.exponential(size=len(rows))
    for op,weight in data.read(league.OUT/"weights.json")["weights"].items():
        group = np.array([r["op"]==op for r in boards])
        w[group] *= weight/w[group].sum()
    weights = torch.from_numpy((w*len(w)).astype(np.float32))
    x = np.stack([r["features"] for r in rows])
    center = np.average(x,axis=0,weights=w)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=w)).clip(.015,None)
    original = s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)
    with torch.no_grad():
        for ix in ids.split(32):
            batch = [rows[i] for i in ix.tolist()]
            raw = original([r["frame"] for r in batch])[0].numpy()
            for k,i in enumerate(ix.tolist()):
                if boards[i]["seed"]==seed:
                    np.testing.assert_allclose(raw[k],rows[i]["original"],rtol=1e-5,atol=7e-5)
                rows[i]["original"] = raw[k].copy()
    for arm in (study.LINEAR,study.DEEP):
        net = Override(seed,arm==study.DEEP).eval()
        net.center.copy_(torch.from_numpy(center))
        net.scale.copy_(torch.from_numpy(scale))
        groups = [{"params":net.public.parameters(),"lr":.007}]
        if net.core is not None:
            groups += [{"params":net.core.encoder.pokemon_encoder.layers[-1].parameters(),"lr":2e-5},
                       {"params":net.core.head.parameters(),"lr":1e-4}]
        opt = torch.optim.AdamW(groups,eps=1e-5,weight_decay=.01)
        g = torch.Generator().manual_seed(305827+seed)
        history = []
        for epoch in range(8):
            for ix in ids[torch.randperm(len(rows),generator=g)].split(32):
                z = net([rows[int(i)] for i in ix])
                prob = z.sigmoid()
                kl = prob*torch.nn.functional.logsigmoid(z)+(1-prob)*torch.nn.functional.logsigmoid(-z)+np.log(2)
                loss = (weights[ix]*(-prob*target[ix]+.12*kl)).mean()+.012*net.public.weight.square().sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                z = torch.cat([net([rows[int(i)] for i in ix]) for ix in ids.split(32)])
                history.append(dict(epoch=epoch+1,overrides=int((z>0).sum()),fit_advantage=float((weights*(z>0)*target).mean())))
        dest = path(seed,arm)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(seed=seed,arm=arm,state=net.state_dict()),tmp)
        tmp.replace(dest)
        league.write_locked(OUT/"models"/f"{arm}-{seed}.json",dict(seed=seed,arm=arm,boards=len(rows),history=history,sha256=league.v1.filehash(dest)))
        print(seed,arm,history[-1],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=4)
    a = p.parse_args()
    data.init()
    s.old.exp.pool(fit,list(data.SEEDS),a.jobs)

