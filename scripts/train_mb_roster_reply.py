"""Refit the public joint reply model to roster-averaged BC logits on its original fixtures."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_roster_order_forecast as order
import eval_mb_roster_order_forecast as games

data, league, response = order.data, order.league, order.response
NAME="sketch5-mb-roster-reply-training"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ARM="trainedrosterreplies"
SOURCE=data.OUT


def path(r,rep):
    return RUN/"legal-logits"/f"{r['index']}-{rep}.pkl.gz"


def cache(task):
    r,rep=task
    file=path(r,rep)
    if file.exists(): return
    def capture(row,old,new):
        ids=torch.from_numpy(row["ids"]).long()
        legal=ids>=0
        base=old.gather(2,ids.clamp_min(0)).half()
        torch.testing.assert_close(base[legal],torch.from_numpy(row["prior"])[legal],rtol=0,atol=0)
        alt=new.gather(2,ids.clamp_min(0)).masked_fill(~legal,0).half().numpy()
        return dict(request=row["request"],logits=alt)
    write=league.write_locked
    def save(p,obj):
        if p==file:
            return data.save_gzip(p,obj)
        return write(p,obj)
    with patch.object(order,"measure",capture),patch.object(order,"dest",path),patch.object(league,"write_locked",save):
        order.replay(task)


def collect(jobs):
    files=[Path(__file__),Path(order.__file__),Path(response.__file__),OUT/"protocol.md",
           SOURCE/"data.json",order.OUT/"game-lock.json",games.study.OUT/"inputs.json",
           *[response.checkpoint(s) for s in data.SEEDS]]
    groups=data.fixture_bank()
    league.write_locked(OUT/"inputs-v2.json",dict(fixtures=groups,validation=order.OUT.name,
          hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))
    tasks=[(r,rep) for r in groups for rep in range(2)]
    rng=np.random.default_rng(78914531)
    pending=[t for t in tasks if not path(*t).exists()]
    order.wide.exp.pool(cache,[pending[i] for i in rng.permutation(len(pending))],jobs)
    summary=[]
    for r,rep in tasks:
        f=path(r,rep);v=data.load_gzip(f)
        summary.append(dict(**{k:x for k,x in v.items() if k!="rows"},
                       positions=len(v["rows"]),sha256=league.v1.filehash(f)))
    league.write_locked(OUT/"logits.json",summary)
    print("replayed",len(summary),"games",sum(x["positions"] for x in summary),"decisions",flush=True)


def bank():
    b=response.bank()
    i=0
    for g in data.read(SOURCE/"data.json")["fixtures"]:
        record=data.load_gzip(path(g,g["rep"]))
        archive=data.load_gzip(data.filename(g,g["rep"]))
        assert all(g[k]==record[k] for k in ("index","sim","lineup"))
        assert record["opp_lineup"]==g["opponent_lineup"]
        for repeated,y in zip(record["rows"],archive["rows"],strict=True):
            assert repeated["request"]==y["request"] and int(b["fixture"][i])==g["index"]
            x=torch.from_numpy(repeated["logits"])
            assert x.shape==y["prior"].shape and torch.isfinite(x).all()
            b["prior"][i,:,:,:x.shape[-1]]=x
            i+=1
    assert i==len(b["prior"])
    return b


class Frozen:
    def __init__(self,checkpoint):
        self.temp=checkpoint["temperature"]
        self.layers=[torch.tensor(checkpoint[name][f]) for name in ("hidden","output") for f in ("weight","bias")]
    def __call__(self,x,prior):
        h,b,w,c=self.layers
        bias=((x.float()@h.T+b).tanh()@w.T+c).squeeze(-1).clamp(-8,8)
        return self.temp*prior.float()+bias,bias


def model_path(seed):return OUT/"models"/f"{seed}.json"


def fit(seed):
    if model_path(seed).exists() and (OUT/f"forecast-{seed}.json").exists():return
    b=bank()
    archived=data.read(response.checkpoint(seed))
    valid=b["held"].nonzero().flatten()
    fixed=response.assess(Frozen(archived),b,valid)
    drafts=RUN/"fitting"/str(seed)
    drafts.mkdir(parents=True,exist_ok=True)
    with patch.object(response,"bank",lambda:b),patch.object(data,"OUT",drafts):
        response.fit(seed)
        trained=data.read(response.checkpoint(seed))
    trained["id"]=f"roster-averaged-joint-reply-{seed}"
    report=data.read(drafts/f"prediction-{seed}.json")
    refit=report["comparison"]["learned"]
    repeated=response.assess(Frozen(trained),b,valid)
    assert np.isclose(repeated["weighted_nll"],refit["weighted_nll"],atol=1.e-6)
    league.write_locked(model_path(seed),trained)
    league.write_locked(OUT/f"forecast-{seed}.json",dict(seed=seed,fixed=fixed,refit=refit,
                        epochs=report["epochs"],curves=report["curves"],inner=report["internal_fixtures"],
                        fitting=report["fitting_rows"],supported=report["supported_fitting_rows"]))


def fit_all(jobs):
    manifests=[p for p in (OUT/"inputs.json",OUT/"inputs-v2.json") if p.exists()]
    assert manifests
    refs=[*manifests,OUT/"logits.json",Path(__file__)]
    league.write_locked(OUT/"fit-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    order.wide.exp.pool(fit,list(data.SEEDS),min(jobs,4))


@functools.lru_cache(maxsize=4)
def model(seed):
    return data.read(model_path(seed))


def policy(seed,arm,own,foe,audit):
    assert arm==ARM
    with patch.object(games.study.inc.ev.gate,"fitted",model):
        return games.policy(seed,games.ARM,own,foe,audit)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("collect","fit"));p.add_argument("--jobs",type=int,default=17)
    args=p.parse_args();data.init()
    (collect if args.stage=="collect" else fit_all)(args.jobs)

