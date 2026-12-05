"""Collect one naturally visited crossed-action board per fresh champion matchup."""
import argparse
import functools
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_belief_training_factorial as prior
import mb_crossed_allies as cross
import mb_joint_search_value as search

data,league,exp,inc=prior.data,prior.league,prior.exp,cross.incumbent
NAME="sketch5-mb-wide-partner-credit"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ARMS=("deeppartneradd","deeppartnerjoint","widepartneradd","widepartnerjoint")
CHAMPIONS=league.OPPONENTS[-2:]


def ranking(*parts):
    return hashlib.sha256("|".join(map(str,parts)).encode()).digest()


def schedules():
    teams=sorted(exp.inputs()["training_teams"])
    dev=data.read(league.v1.OUT/"development.json");reserved=data.read(league.v1.OUT/"rosters.json")
    held={r[k] for r in exp.inputs()["forecast_fixtures"] if r["validation"] for k in ("own","foe")}
    sealed=set(dev["a"]+dev["b"]+reserved["test_a"]+reserved["test_b"])|held
    blocked={league.v1.filehash(data.ROOT/t) for t in sealed}
    assert all(league.v1.filehash(data.ROOT/t) not in blocked for t in teams)
    previous=(exp.inputs()["forecast_fixtures"]+exp.inputs()["matrix"]+data.old.pick_fixtures()
              +data.read(prior.OUT/"inputs.json")["matrix"]+data.read(exp.games.OUT/"inputs.json")["matrix"]
              +data.read(exp.previous.OUT/"inputs.json")["matrix"])
    used={tuple(sorted((r["own"],r["foe"]))) for r in previous}
    rng=np.random.default_rng(97140855)
    fitting=[]
    while len(fitting)<1600:
        a,b=rng.choice(teams,2,replace=False).tolist();key=tuple(sorted((a,b)))
        if key in used:continue
        used.add(key);i=len(fitting);op=i%2
        fitting.append(dict(index=i,own=a,foe=b,op=CHAMPIONS[op],seed=data.SEEDS[(i//2)%4],validation=False,
                     seat=("p1","p2")[(i//8+op)%2],sim=1683900000+37*i))
    cells={(s,o):[] for s in data.SEEDS for o in league.OPPONENTS}
    quota=dict(zip(league.OPPONENTS,(2,2,2,5,5),strict=True))
    banned={league.v1.filehash(data.ROOT/k) for k in set(teams+dev["a"]+dev["b"]+reserved["test_a"]+reserved["test_b"])}
    for i in range(1420000,1860000,8):
        a,b,_,o,s,_,held_flag=exp.previous.fixture(i)
        key=tuple(sorted((a,b)))
        if not held_flag or a==b or key in used or len(cells[s,o])>=quota[o]:continue
        assert all(league.v1.filehash(data.ROOT/k) not in banned for k in key)
        cells[s,o].append((i,a,b));used.add(key)
        if sum(map(len,cells.values()))==64:break
    matrix=[]
    for (seed,op),cases in cells.items():
        for src,a,b in cases:
            i=len(matrix)//2
            for j,(own,foe) in enumerate(((a,b),(b,a))):
                matrix.append(dict(index=i,direction=j,source=src,own=own,foe=foe,op=op,seed=seed,
                             seat=("p1","p2")[(i+seed+j)%2],sim=1513300000+39*i+j))
    assert len(matrix)==128
    return teams,fitting,matrix


def lock():
    teams,fitting,matrix=schedules()
    with patch.object(data.old.probe,"RUN",RUN):bridge=data.old.probe.write_bridge()
    refs=[Path(__file__),OUT/"protocol.md",Path(cross.__file__),Path(search.__file__),bridge,data.ROOT/"simulator/bridge.cjs",
          *[inc.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(training_teams=teams,fitting=fitting,matrix=matrix,
                 hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def rootfile(i):return RUN/"roots"/f"{i}.pkl.gz"


@functools.lru_cache(maxsize=16)
def root(i):return data.load_gzip(rootfile(i))


@torch.no_grad()
def collect(r):
    i=r["index"]
    if rootfile(i).exists():return
    rng=np.random.default_rng([8441372,i])
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    choose=inc.policy(r["seed"],r["own"],r["foe"],"modalreply")
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    kept=None;eligible=request=0
    while True:
        obs=m.obs();raw=data.batch_obs(obs)
        def capture(*args):
            nonlocal eligible,kept
            res,record=search.capture(*args)
            if record is None:return res
            options=cross.alternatives(record["actions"],record["base"],record["actions"].index(res["action"]))
            if not options:return res
            eligible+=1
            if rng.integers(eligible):return res
            _,ids=max(options,key=lambda q:q[0])
            acts=[record["actions"][k] for k in ids]
            assert acts[0]==res["action"]
            kept=dict(request=request,turn=m.battle.turn,digest=data.old.digest(obs),prefix=m.battle.input_log[2:].copy(),
                      actions=acts,orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in acts],
                      scores=np.asarray(record["base"])[ids].tolist(),world_features=record["features"][ids],
                      embeddings={s:cross.embedding.semantic(s,raw,acts) for s in data.SEEDS})
            return res
        with patch.object(league,"plan",capture):
            a=choose(m,m.view,raw)
        done,reward=m.step(a);request+=1
        if done:break
    data.save_gzip(rootfile(i),dict(**r,lineup=m.lineup,opponent_lineup=m.opponent.lineup,requests=request,
                        eligible=eligible,reward=reward,boards={} if kept is None else {str(kept["request"]):kept}))


def roots(jobs):
    cases=data.read(OUT/"inputs.json")["fitting"]
    selected=None
    for start in range(0,len(cases),160):
        # The first 640 openings may be collected as one batch.
        if start in (160,320,480):continue
        end=640 if start==0 else start+160
        exp.pool(collect,[r for r in cases[start:end] if not rootfile(r["index"]).exists()],jobs)
        groups={op:[] for op in CHAMPIONS}
        for r in cases[:end]:
            g=root(r["index"])
            if g["boards"] and len(groups[r["op"]])<256:
                key,b=next(iter(g["boards"].items()))
                groups[r["op"]].append(dict(**r,key=key,digest=b["digest"],request=b["request"],turn=b["turn"],
                    lineup=g["lineup"],opp_lineup=g["opponent_lineup"],actions=b["actions"],orders=b["orders"]))
        if all(len(v)==256 for v in groups.values()):
            selected=groups;break
    if selected is None:raise RuntimeError("Locked reserve of fitting openings exhausted")
    rows=[]
    for op,records in selected.items():
        deep={r["index"] for r in sorted(records,key=lambda x:ranking("deep",x["index"]))[:64]}
        for r in records:rows.append(dict(**r,draws=8 if r["index"] in deep else 2))
    assert len({tuple(sorted((r["own"],r["foe"]))) for r in rows})==512
    assert len({r["digest"] for r in rows})==512
    league.write_locked(OUT/"boards.json",dict(attempted=end,rows=rows,terminal=sum(r["draws"]*4 for r in rows)))
    print("locked",len(rows),"distinct boards from",end,"openings",flush=True)


def ending(i,key,draw):return RUN/"endings"/f"{i}-{key}-{draw}.json"


def finish(task):
    with patch.object(cross,"root",root),patch.object(cross,"ending_file",ending),patch.object(cross,"RUN",RUN):
        cross.finish(task)


def endings(jobs):
    records=data.read(OUT/"boards.json")["rows"]
    tasks=[(r["index"],r["key"],d) for r in records for d in range(r["draws"])]
    rng=np.random.default_rng(655971)
    exp.pool(finish,[tasks[i] for i in rng.permutation(len(tasks)) if not ending(*tasks[i]).exists()],jobs)
    audit=[];different=0
    for r in records:
        draws=[]
        for j in range(r["draws"]):
            val=data.read(ending(r["index"],r["key"],j))
            assert (val["digest"],val["draw"],val["orders"],val["index"])==(r["digest"],j,r["orders"],r["index"])
            assert len(val["scores"])==4 and np.isin(val["scores"],[0,.5,1]).all()
            different+=int(len(set(val["scores"]))>1)
            draws.append(val["scores"])
        audit.append(dict(index=r["index"],key=r["key"],outcomes=draws))
    assert sum(len(r["outcomes"])*4 for r in audit)==7168
    league.write_locked(OUT/"outcomes.json",dict(rows=audit,discriminating_draws=different,terminal=7168))
    print("audited 7168 terminal effects",different,"draws separated actions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","roots","endings","drive"));p.add_argument("--jobs",type=int,default=48)
    a=p.parse_args();data.init()
    if a.stage=="drive":
        import drive_mb_natural_actor_recovery as runner
        for k in ("lock","roots","endings"):runner.stage(RUN,k,Path(__file__).name,k,"--jobs",a.jobs)
    elif a.stage=="lock":lock()
    elif a.stage=="roots":roots(a.jobs)
    else:endings(a.jobs)

