"""Record the searched alternatives behind a champion's observed joint commands."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import to_id_str
import mb_contextual_reply_learning as data

league=data.league
NAME="sketch5-mb-reply-search-distillation"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME


def path(r):
    return RUN/"teachers"/f"{r['index']}.json"


@torch.no_grad()
def collect(r):
    if path(r).exists():return
    g=data.load_gzip(data.filename(r,0))
    actor=data.context.policy(r["seed"],r["own"],r["foe"],"heuristic")
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],g["sim"],r["seat"],preview="native")
    assert (m.lineup,m.opponent.lineup)==(g["lineup"],g["opponent_lineup"])
    torch.manual_seed(g["sim"]+700000000)
    eligible={p["request"]:p for p in g["rows"]};rows=[]
    for request in range(600):
        act=actor(m,m.view,data.batch_obs(m.obs()))
        row=eligible.get(request)
        if row is None:
            done,reward=m.step(act)
        else:
            assert m.battle.needs_action(m.foe) and act==row["actor"] and m.battle.turn==row["turn"]
            moves=[list(mon.moves)[:4] if mon else [] for mon in m.view.opponent_active_pokemon]
            roster=[mon.name for mon in sorted(m.view.opponent_team.values(),key=lambda x:to_id_str(x.name))]
            assert data.encode_order(row["order"],moves,roster)==row["target"]
            trace=[]
            def capture(*args):
                res=data.ORIGINAL_PLANNER(*args)
                if trace:return res
                view=args[2]
                def order(a):return league.text_choice(view,a).removeprefix("/choose ")
                chosen=order(res["action"])
                record=dict(request=request,turn=row["turn"],chosen=chosen,commands=[],tokens=[],scores=[])
                if res["ids"] is not None:
                    cmds=[order(a) for a in res["pairs"][res["ids"]].tolist()]
                    scores=np.asarray(res["values"]+res["gap"])
                    assert chosen==cmds[int(scores.argmax())]
                    record.update(commands=cmds,tokens=[data.encode_order(cmd,moves,roster) for cmd in cmds],scores=scores.tolist())
                trace.append(record)
                return res
            with patch.object(league,"plan",capture):
                done,reward=m.step(act)
            assert trace and trace[0]["chosen"]==row["order"]
            rows.append(trace[0])
        if done:break
    assert done and (m.battle.turn,reward,len(rows))==(g["turns"],g["reward"],len(eligible))
    league.v1.save(path(r),dict(**r,sim=g["sim"],lineup=g["lineup"],opp_lineup=g["opponent_lineup"],rows=rows))


def run(jobs):
    data.init();fixtures=[r for r in data.fixture_bank() if r["op"] in league.OPPONENTS[-2:]]
    assert sum(r["validation"] for r in fixtures)==40 and len(fixtures)==206
    refs=[Path(__file__),OUT/"protocol.md",data.OUT/"data.json",league.OUT/"protocol.json"]
    league.write_locked(OUT/"inputs.json",dict(fixtures=fixtures,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    pending=[r for r in fixtures if not path(r).exists()]
    rng=np.random.default_rng(79212978)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        fs=[pool.submit(collect,pending[i]) for i in rng.permutation(len(pending))]
        for n,f in enumerate(as_completed(fs),1):
            f.result()
            if n%32==0 or n==len(fs):print(n,"/",len(fs),flush=True)
    league.write_locked(OUT/"collection.json",dict(games=[dict(index=r["index"],sha256=league.v1.filehash(path(r))) for r in fixtures]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=15);run(p.parse_args().jobs)

