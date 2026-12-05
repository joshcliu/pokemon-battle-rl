"""Count changed searched moves and fallback commands on an outcome-blind full-game sample."""
import argparse
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

import eval_mb_joint_fallback as study
from report_mb_benchmark_league import read_rows
from vgc_posttrain import Match,batch_obs

p=study.parent
league=study.league


def cases():
    rows=read_rows("round2-heuristic","screen",list(study.data.SEEDS))
    return [r for r in rows if r["pair"]==((r["seed"]-2)*4+league.OPPONENTS.index(r["opponent"])*3)%16]


@torch.no_grad()
def trace(r):
    protocol=study.data.read(league.OUT/"protocol.json")
    pair=r["pair"]
    own,foe=protocol["team_a"][pair],protocol["team_b"][(pair+1)%16]
    if r["direction"]:own,foe=foe,own
    assert [Path(own).stem,Path(foe).stem]==[r["own"],r["foe"]]
    m=Match();seed=r["seed"]
    play=p.policy(seed,own,foe,"heuristic",study.BOTH)
    league.league_opponent(m,r["opponent"],own,foe)
    m.reset(own,foe,r["sim"],r["seat"],preview="native")
    assert [m.lineup,m.opponent.lineup]==[r["lineup"],r["opp_lineup"]]
    torch.manual_seed(r["sim"]+700_000_000)
    original=study.data.search_value.capture
    moves=[]
    done=False
    while not done:
        seen={}
        def capture(*args):
            raw,record=original(*args)
            seen.update(action=raw["action"],searched=record is not None,legal=len(raw["pairs"]))
            return raw,record
        with patch.object(study.data.search_value,"capture",capture):
            new=play(m,m.view,batch_obs(m.obs()))
        baseline=seen["action"]
        changed=new!=baseline
        reason=("searched" if seen["searched"] else "one_legal_order" if seen["legal"]==1
                else "forced_replacement" if any(m.view.force_switch) else "other_fallback")
        row=dict(turn=m.battle.turn,kind=reason,changed=changed)
        if changed:
            row.update(parent=league.text_choice(m.view,baseline),learned=league.text_choice(m.view,new),
                       slots=sum(a!=b for a,b in zip(baseline,new,strict=True)))
        moves.append(row)
        done,reward=m.step(baseline)
    assert r["reward"]==reward and r["turns"]==m.battle.turn and r["decisions"]==len(moves)
    return {k:r[k] for k in ("seed","sim","opponent","own","foe","seat","lineup","opp_lineup","reward")}|dict(moves=moves)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=8)
    args=ap.parse_args()
    study.data.probe.init()
    rs=cases()
    assert len(rs)==40
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=study.data.probe.init) as pool:
        results=list(pool.map(trace,rs))
    counts=Counter();changes=Counter()
    for r in results:
        for m in r["moves"]:
            counts[m["kind"]]+=1
            changes[m["kind"]]+=m["changed"]
    league.v1.save(study.OUT/"trace.json",dict(fixtures=results,decisions=dict(counts),changed=dict(changes)))
    print(dict(counts),dict(changes),flush=True)

