"""Fit matched sampled-root and deployed-root students with leave-both-rosters-out validation."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_joint_search_value as value
import measure_mb_on_policy_joint as on
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-joint-root-transfer"
OUT=on.OUT.parent/NAME
RUN=on.RUN.parent/NAME
SCALE=.25
league=on.probe.league


@torch.no_grad()
def features(example):
    i=example["id"]
    dest=RUN/"features"/f"{i}.json"
    if dest.exists():return
    root=on.read(on.RUN/"roots"/f"{i}.json")
    own,foe,seat,op,seed,sim,_=on.probe.data.fixture(i)
    play=league.battle_policy("heuristic",seed,own,foe,"candidate")
    m=Match()
    league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native")
    for step in root["prefix"]:m.battle.step(step["choices"])
    assert on.observation(m)==root["digest"]
    recorded={}
    def observe(*args):
        result,data=value.capture(*args)
        recorded.update(data)
        return result
    with patch.object(league,"plan",observe):actual=play(m,m.view,batch_obs(m.obs()))
    assert list(actual)==root["actions"][0]
    sampled=on.read(value.RUN/"rows-v2"/f"{i}.json")
    fields={k:root[k] for k in ("id","sim","own","foe","op","seed","seat","lineup","opp_lineup")}
    def pack(source,actions,endings):
        selected=[source["actions"].index(a) for a in actions]
        return dict(features=np.asarray(source["features"]).tolist(),base=np.asarray(source["base"]).tolist(),
                    measured=selected,outcomes=np.asarray(endings).mean(0).tolist(),op=op)
    record={**fields,"searched":pack(recorded,root["actions"],example["terminal"]),
            "sampled":pack(sampled,example["sampled_actions"],example["sampled_outcomes"])}
    for name in ("searched","sampled"):
        rs=record[name]
        assert rs["base"][rs["measured"][0]]>=max(rs["base"])-1e-8
    league.v1.save(dest,record)


def select(training,test,seed,weights):
    params=value.fitting(training,seed,weights)
    corrected=np.asarray(test["base"])+SCALE*value.predicted(test,params)
    chosen=int(np.argmax(corrected[test["measured"]]))
    return dict(chosen=chosen,gain=test["outcomes"][chosen]-test["outcomes"][0])


def train(rows):
    weights=on.read(league.OUT/"weights.json")["weights"]
    fits=[]
    for r in rows:
        held={r["own"],r["foe"]}
        available=[x for x in rows if held.isdisjoint((x["own"],x["foe"]))]
        assert len(available)>=25 and all(any(a["op"]==op for a in available) for op in weights)
        scores={}
        for source in ("sampled","searched"):
            scores[source]=[select([x[source] for x in available],r["searched"],s,weights) for s in league.SEEDS]
        fits.append({k:r[k] for k in ("id","sim","own","foe","op","seed","seat","lineup","opp_lineup")}|
                    dict(training_ids=[x["id"] for x in available],students=scores))
    rng=np.random.default_rng(7413092)
    mean=np.zeros(5)
    boot=np.zeros((20000,5))
    for op,w in weights.items():
        values=[]
        for r in fits:
            if r["op"]!=op:continue
            a,b=[r["students"][k] for k in ("sampled","searched")]
            ga,gb=[np.mean([x["gain"] for x in arm]) for arm in (a,b)]
            ca,cb=[np.mean([x["chosen"]!=0 for x in arm]) for arm in (a,b)]
            values.append([ga,gb,gb-ga,ca,cb])
        z=np.array(values)
        mean+=w*z.mean(0)
        boot+=w*z[rng.choice(len(z),size=(len(boot),len(z)))].mean(1)
    names=("sampled_student","searched_student","paired_difference","sampled_changed","searched_changed")
    metrics={k:dict(estimate=float(mean[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,k in enumerate(names)}
    for source in ("sampled","searched"):
        for seed in league.SEEDS:
            league.write_locked(OUT/f"{source}-{seed}.json",value.fitting([r[source] for r in rows],seed,weights))
    league.v1.save(OUT/"transfer.json",dict(metrics=metrics,fixtures=fits,scale=SCALE))
    print(metrics,flush=True)


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--jobs",type=int,default=10)
    n=args.parse_args().jobs
    on.probe.init()
    sources=(on.OUT/"comparison.json",value.OUT/"selection.json",Path(__file__),Path(value.__file__),OUT/"protocol.md")
    league.write_locked(OUT/"inputs.json",dict(scale=SCALE,hashes={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in sources}))
    rows=on.read(on.OUT/"comparison.json")["fixtures"]
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context("spawn"),initializer=on.probe.init) as pool:
        list(pool.map(features,rows))
    train([on.read(RUN/"features"/f"{r['id']}.json") for r in rows])


if __name__=="__main__":main()

