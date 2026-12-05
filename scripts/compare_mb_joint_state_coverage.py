"""Compare actual deployed visits to the starting positions used for joint-action training."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import mb_joint_search_value as calibrator
import measure_mb_continuation_credit as probe
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-joint-state-coverage"
RUN=probe.league.ROOT/"runs"/NAME
OUT=probe.league.ROOT/"results"/NAME


def active(view):
    def names(team):
        return [p.name if p is not None and not p.fainted else None for p in team]
    return names(view.active_pokemon)+names(view.opponent_active_pokemon)


@torch.no_grad()
def collect(job):
    i,j,panel,source=job
    dest=RUN/"positions"/f"{i}.json"
    if dest.exists():return
    g=probe.read(i)
    root=g["rows"][j]
    own,foe,seat,op,seed,sim,_=probe.data.fixture(i)
    play=probe.league.battle_policy("heuristic",seed,own,foe,"candidate")
    match=Match()
    probe.league.league_opponent(match,op,own,foe)
    model=probe.expert.policy(seed,2)
    match.reset(own,foe,sim,seat,preview="native")
    rng=torch.Generator().manual_seed(sim+1020)
    past=[]
    for _ in range(root["request"]):
        p,score=probe.expert.prior_scores(model,batch_obs(match.obs()),match.view,seed)
        pick=torch.multinomial(torch.from_numpy(score/1.5).softmax(0),1,generator=rng).item()
        action=p[pick].tolist()
        past.append(action)
        assert not match.step(action)[0]
    np.testing.assert_array_equal(match.obs()["observation"],root["obs"])
    previous=active(match.view)
    match.reset(own,foe,sim,seat,preview="native")
    assert (match.lineup,match.opponent.lineup)==(g["lineup"],g["opp_lineup"])
    torch.manual_seed(sim+700_000_000)
    first=None
    done=False
    for n,old_action in enumerate(past):
        chosen=play(match,match.view,batch_obs(match.obs()))
        if first is None and list(chosen)!=old_action:first=n
        done,_=match.step(chosen)
        if done:break
    record=dict(index=i,root=j,source=source,panel=panel,seed=seed,sim=sim,op=op,own=g["own"],foe=g["foe"],
                seat=seat,lineup=match.lineup,opp_lineup=match.opponent.lineup,request=root["request"],
                training_turn=root["turn"],deployed_turn=match.battle.turn,ended=bool(done),first_action_change=first,
                training_active=previous,deployed_active=None,exact=False,same_active=False,still_legal=0,
                training_orders=root["orders"])
    if not done:
        now=active(match.view)
        raw=match.obs()
        exact=all(np.array_equal(raw[k],v) for k,v in (("observation",root["obs"]),))
        same=now==previous
        if first is None:assert exact
        count=0
        if same:
            pairs,_=probe.expert.distribution(model,batch_obs(raw))
            orders={probe.expert.text_choice(match.view,p.tolist()).removeprefix("/choose ") for p in pairs}
            count=sum(o in orders for o in root["orders"])
        record.update(exact=exact,same_active=same,still_legal=count,deployed_active=now)
    probe.league.v1.save(dest,record)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=12)
    args=ap.parse_args()
    probe.init()
    jobs=[s for s in calibrator.cases() if s[2]!="diagnostic"]
    files=(Path(__file__),OUT/"protocol.md",calibrator.OUT/"inputs-v2.json")
    probe.league.write_locked(OUT/"inputs.json",dict(fixtures=jobs,hashes={str(p.relative_to(probe.league.ROOT)):probe.league.v1.filehash(p) for p in files}))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=probe.init) as pool:
        for n,_ in enumerate(pool.map(collect,jobs),1):
            if n%64==0:print(n,"/",len(jobs),flush=True)
    rows=[json.loads((RUN/"positions"/f"{i}.json").read_text()) for i,*_ in jobs]
    stats={}
    for panel in ("fit","val48","val40","all"):
        r=[s for s in rows if panel=="all" or s["panel"]==panel]
        stats[panel]=dict(positions=len(r),ended=sum(x["ended"] for x in r),same_obs=sum(x["exact"] for x in r),
            same_active=sum(x["same_active"] for x in r),same_turn=sum(not x["ended"] and x["training_turn"]==x["deployed_turn"] for x in r),
            still_legal=sum(x["still_legal"] for x in r),total_original_orders=sum(len(x["training_orders"]) for x in r))
    probe.league.v1.save(OUT/"visits.json",dict(stats=stats,fixtures=rows))
    print(stats,flush=True)


if __name__=="__main__":main()

