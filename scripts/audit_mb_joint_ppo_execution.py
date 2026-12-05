"""Count final PPO decisions separately from proposal-coordinate eligibility."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import eval_mb_onpolicy_final_critic as experiment

parent,data,league,OUT,RUN=experiment.study,experiment.data,experiment.league,experiment.OUT,experiment.RUN


def path(r,arm):
    return RUN/"execution-audit"/arm/f"{r['index']}-{r['direction']}.json"


def replay(task):
    r,arm=task
    dest=path(r,arm)
    if dest.exists():return
    audit={}
    choose=parent.policy(r["seed"],arm,parent.UPDATES,r["own"],r["foe"],audit)
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    count=0
    original=parent.previous.prepare
    def record(*args):
        nonlocal count
        count+=1
        return original(*args)
    with patch.object(parent.previous,"prepare",record):
        for _ in range(600):
            done,reward=m.step(choose(m,m.view,data.batch_obs(m.obs())))
            if done:break
    assert done
    ref=data.read(experiment.path(r,arm))
    h=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert h==ref["digest"] and (1+reward)/2==ref["score"]
    assert audit.get("changed",0)==ref["audit"].get("changed",0)<=count
    league.write_locked(dest,dict(index=r["index"],direction=r["direction"],seed=r["seed"],arm=arm,
            counted=count,changed=audit.get("changed",0),digest=h,old_counter=ref["audit"].get("eligible",0)))


def main(jobs):
    sel=data.read(OUT/"selection.json")
    tasks=[(r,a) for r in sel["fixtures"] for a in parent.ARMS]
    parent.s.old.exp.pool(replay,[t for t in tasks if not path(*t).exists()],jobs)
    rows=[data.read(path(*t)) for t in tasks]
    counts={}
    for a in parent.ARMS:
        group=[g for g in rows if g["arm"]==a]
        assert len(group)==128
        counts[a]={k:sum(g[k] for g in group) for k in ("counted","changed","old_counter")}
    league.write_locked(OUT/"execution-counts.json",dict(by_arm=counts,fixtures=rows))
    print(counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=40)
    args=p.parse_args()
    data.init()
    main(args.jobs)

