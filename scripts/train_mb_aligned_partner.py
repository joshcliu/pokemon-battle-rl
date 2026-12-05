"""Recompute the same measured joint actions under the forecast the actor will actually use."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_wide_partner_credit as train
import eval_mb_roster_order_forecast as forecast

study, exp, data, league = train.study, train.exp, train.data, train.league
NAME = "sketch5-mb-aligned-partner-training"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
FROZEN, ADD, JOINT = "canonicalwidejoint", "widealignedadd", "widealignedjoint"
SOURCE_OUT = study.OUT


def path(held,i,key):return RUN/"boards"/("held" if held else "fit")/f"{i}-{key}.pkl.gz"


def tasks():
    fit=[(False,r["index"],r["key"]) for r in data.read(SOURCE_OUT/"boards.json")["rows"]]
    held=[(True,r["index"],r["key"]) for r in train.held_rows()]
    return fit+held


@torch.no_grad()
def replay(task):
    held,i,key=task
    dest=path(*task)
    if dest.exists():return
    r=(exp.actor.study.root(i) if held else study.root(i))
    b=r["boards"][key]
    s,own,foe=r["seed"],r["own"],r["foe"]
    base=study.inc.policy(s,own,foe,"modalreply")
    changed=forecast.policy(s,forecast.ARM,own,foe,{})
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],own,foe)
        m.reset(own,foe,r["sim"],r["seat"],preview="native")
        assert m.lineup==r["lineup"] and m.opponent.lineup==(r["opp_lineup"] if held else r["opponent_lineup"])
        for step in b["prefix"]:
            assert step["op"]=="step"
            m.battle.step(step["choices"])
        raw=m.obs()
        assert data.old.digest(raw)==b["digest"] and m.battle.turn==b["turn"]
        tensor=data.batch_obs(raw)
        samples=[]
        def capture(*args):
            result,record=study.search.capture(*args)
            assert record is not None
            ids=[record["actions"].index(a) for a in b["actions"]]
            samples.append(dict(actions=record["actions"],scores=record["base"][ids],world=record["features"][ids],
                              best=result["action"],covered=result["action"] in b["actions"]))
            return result
        with patch.object(league,"plan",capture):
            base(m,m.view,tensor)
            changed(m,m.view,tensor)
        old,new=samples
        assert old["actions"]==new["actions"]
        np.testing.assert_allclose(old["scores"],b["scores"],rtol=0,atol=1.e-7)
        np.testing.assert_allclose(old["world"],b["world_features"],rtol=0,atol=1.e-6)
        data.save_gzip(dest,dict(index=i,key=key,digest=b["digest"],scores=new["scores"],world_features=new["world"],
                   covered=new["covered"],old_best=old["best"],new_best=new["best"]))
    finally:
        m.battle.close()


def collect(jobs):
    refs=[Path(__file__),Path(train.__file__),OUT/"protocol.md",SOURCE_OUT/"boards.json",SOURCE_OUT/"outcomes.json",
           forecast.OUT/"verified.json",forecast.OUT/"game-lock.json",Path(forecast.forecast.__file__)]
    matrix=tasks()
    league.write_locked(OUT/"inputs.json",dict(boards=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    exp.pool(replay,[r for r in matrix if not path(*r).exists()],jobs)
    summary=[]
    for held,i,k in matrix:
        f=path(held,i,k);v=data.load_gzip(f)
        summary.append(dict(held=held,index=i,key=k,digest=v["digest"],best_inside=v["covered"],changed=v["old_best"]!=v["new_best"],hash=league.v1.filehash(f)))
    league.write_locked(OUT/"features.json",summary)


def rows(held):
    result=train.held_rows() if held else train.training_rows()
    for r in result:
        x=data.load_gzip(path(held,r["index"],r["key"]))
        assert x["digest"]==r["board"]["digest"]
        r["board"]=dict(r["board"],scores=x["scores"],world_features=x["world_features"])
        r["covered"]=x["covered"]
    return result


def fit(task):
    s,arm=task
    aligned=rows(False)
    with patch.object(train,"training_rows",lambda:aligned),patch.object(study,"OUT",OUT):
        train.fit_one((s,arm))


def model(arm,seed):
    if arm==FROZEN:return train.data.read(SOURCE_OUT/"models"/f"widepartnerjoint-{seed}.json")
    return data.read(OUT/"models"/f"{arm}-{seed}.json")


def fit_all(jobs):
    refs=[OUT/"features.json",OUT/"inputs.json",Path(__file__)]
    league.write_locked(OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    exp.pool(fit,[(s,a) for s in data.SEEDS for a in (ADD,JOINT)],jobs)
    tests=[]
    for r in rows(True):
        s,b=r["seed"],r["board"];scores=np.asarray(b["scores"])
        initial=int(scores.argmax());q=r["ys"].mean(0)
        picks=[]
        for arm in (FROZEN,ADD,JOINT):
            m=model(arm,s);x=train.design(b,s,arm.endswith("joint"))
            picks.append(train.choose(x,(scores-scores.max())/train.TEMP,m["coef"],m["strength"]))
        tests.append(dict(index=r["index"],op=r["op"],key=r["key"],covered=r["covered"],initial=initial,picks=picks,v=(q[picks]-q[initial]).tolist()))
    metrics=dict(zip((FROZEN,ADD,JOINT),train.payoff.paired(tests),strict=True))
    league.write_locked(OUT/"branches.json",dict(metrics=metrics,rows=tests))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("collect","fit"));p.add_argument("--jobs",type=int,default=16)
    args=p.parse_args();data.init()
    (collect if args.stage=="collect" else fit_all)(args.jobs)

