"""Score the actual searched command alongside the four orders used for policy improvement."""
import argparse
import hashlib
import json
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import torch

import measure_mb_continuation_credit as probe
from vgc_posttrain import batch_obs,players

NAME="sketch5-mb-search-action-reference"
OUT=probe.league.ROOT/"results"/NAME
RUN=probe.league.ROOT/"runs"/NAME


@torch.no_grad()
def collect(job):
    r,j=job;i=r["index"];dest=RUN/"rows"/f"{i}.json"
    if dest.exists():return
    g=probe.read(i);root=g["rows"][j]
    own,foe,seat,op,seed,sim,_=probe.data.fixture(i)
    play=probe.league.battle_policy("heuristic",seed,own,foe,"candidate")
    with patch.object(probe,"RUN",RUN):m=probe.branch_match()
    m.opponent=players()[1]
    probe.league.league_opponent(m,op,own,foe)
    setup=(own,foe,sim,seat);m.reset(*setup,preview="native")
    rng=torch.Generator().manual_seed(sim+1020);model=probe.expert.policy(seed,2)
    for _ in range(root["request"]):
        p,x=probe.expert.prior_scores(model,batch_obs(m.obs()),m.view,seed)
        ix=torch.multinomial(torch.from_numpy(x/1.5).softmax(0),1,generator=rng)
        assert not m.step(p[int(ix)].tolist())[0]
    np.testing.assert_array_equal(m.obs()["observation"],root["obs"])
    actual=play(m,m.view,batch_obs(m.obs()))
    order=probe.expert.text_choice(m.view,actual).removeprefix("/choose ")
    prefix=m.battle.input_log[2:].copy()
    choices=root["actions"].tolist()
    index=choices.index(actual) if actual in choices else None
    if index is None or i%7==0:
        y=[]
        for d in range(probe.DRAWS):
            m.reset(*setup,preview="native")
            assert [m.lineup,m.opponent.lineup]==r["lineups"]
            for step in prefix:m.battle.step(step["choices"])
            np.testing.assert_array_equal(m.obs()["observation"],root["obs"])
            key=hashlib.sha256(f"deployed-credit-{sim}-{root['request']}-{d}".encode()).digest()
            m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
            m.opponent.generator.manual_seed(sim+2250031+d*153321)
            done,reward=m.step(actual)
            while not done:done,reward=m.step(play(m,m.view,batch_obs(m.obs())))
            y.append((reward+1)/2)
        if index is not None:assert y==[row[index] for row in r["deployed"]]
        replayed=True
    else:
        y=[row[index] for row in r["deployed"]]
        replayed=False
    probe.league.v1.save(dest,dict(index=i,parent_order=order,parent_action=actual,member=index,
        deployed=y,replayed=replayed,opponent=op,own=r["own"],foe=r["foe"],seat=seat,sim=sim))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=8)
    args=ap.parse_args();probe.init()
    with patch.object(probe,"RUN",RUN):bridge=probe.write_bridge()
    records=json.loads((probe.OUT/"transfer.json").read_text())["records"]
    mapping=dict(json.loads((probe.OUT/"inputs.json").read_text())["cases"])
    tasks=[(r,mapping[r["index"]]) for r in records]
    probe.league.write_locked(OUT/"inputs.json",dict(protocol=probe.league.v1.filehash(OUT/"protocol.md"),
        original=probe.league.v1.filehash(probe.OUT/"transfer.json"),source=probe.league.v1.filehash(probe.league.ROOT/"scripts/measure_mb_search_action_reference.py"),
        bridge=probe.league.v1.filehash(bridge)))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=probe.init) as pool:
        for n,_ in enumerate(pool.map(collect,tasks),1):
            if n%10==0:print(n,"/ 40",flush=True)
    results=[];cases=[]
    for r in records:
        ref=json.loads((RUN/"rows"/f"{r['index']}.json").read_text());cases.append(ref)
        real=np.array(r["deployed"]);baseline=np.array(ref["deployed"])
        cheap=np.array(r["cheap"]).mean(0).argmax()
        delta=[]
        for a,b in ((slice(0,3),slice(3,6)),(slice(3,6),slice(0,3))):
            choose=real[a].sum(0).argmax();held=real[b].mean(0);parent=baseline[b].mean()
            all_five=np.column_stack((baseline,real))
            pick=all_five[a].sum(0).argmax()
            delta.append([held[0]-parent,held[cheap]-parent,held[choose]-parent,all_five[b,pick].mean()-parent])
        results.append(np.mean(delta,axis=0))
    results=np.stack(results)
    weights=json.loads((probe.league.OUT/"weights.json").read_text())["weights"]
    rng=np.random.default_rng(814921);mean=np.zeros(4);boot=np.zeros((10000,4))
    for op,w in weights.items():
        ids=[i for i,r in enumerate(records) if r["opponent"]==op]
        mean+=w*results[ids].mean(0);boot+=w*results[rng.choice(ids,size=(len(boot),len(ids)))].mean(1)
    metrics={name:dict(gain=float(mean[i]),paired_95=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,name in
             enumerate(("actor_prior_vs_search","cheap_choice_vs_search","deployed_four_vs_search","deployed_four_plus_search_vs_search"))}
    result=dict(cases=cases,contained=sum(r["member"] is not None for r in cases),reference_repeats=sum(r["member"] is not None and r["replayed"] for r in cases),
        extra_games=sum(r["replayed"] for r in cases)*6,metrics=metrics)
    probe.league.v1.save(OUT/"reference.json",result)
    print({k:v for k,v in result.items() if k!="cases"},flush=True)


if __name__=="__main__":main()

