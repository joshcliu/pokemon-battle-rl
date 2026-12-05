"""Swap only the foe's unobserved reserve pair at the opening and measure transferable joint moves."""
import argparse
import copy
import hashlib
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

import mb_visited_transformer_data as data
import measure_mb_on_policy_joint as earlier
from vgc_posttrain import batch_obs,players,team_text

NAME="sketch5-mb-hidden-bench-credit"
RUN=data.league.ROOT/"runs"/NAME
OUT=data.league.ROOT/"results"/NAME


def pool():
    return sorted((r for r in data.pick_fixtures() if r["validation"]),key=lambda r:r["sim"])


def fixtures():
    cases=[r for r in pool() if data.read(RUN/"roots"/f"{r['spec'][0]}.json")["eligible"]]
    chosen=[]
    for op,n in zip(data.league.OPPONENTS,(2,2,2,7,7),strict=True):
        chosen.extend(sorted([r for r in cases if r["op"]==op],key=lambda r:r["sim"])[:n])
    assert len(chosen)==20
    return [r["spec"][0] for r in chosen]


def make(i):
    own,foe,seat,op,seed,sim,_=data.probe.data.fixture(i)
    _,prior=data.probe.expert.public_info(own,foe,seed)
    play=data.league.battle_policy("heuristic",seed,own,foe,"candidate")
    with patch.object(data.probe,"RUN",RUN):
        match=data.probe.branch_match()
    match.opponent=copy.copy(players()[1])
    data.league.league_opponent(match,op,own,foe)
    return own,foe,seat,op,seed,sim,prior,play,match


def reset(match,own,foe,sim,seat,line):
    if line is None:
        match.reset(own,foe,sim,seat,preview="native")
        return
    def custom(view,seed):
        p=match.opponent
        p.lineup=line
        for n,mon in enumerate(view.team.values(),1):
            mon._selected_in_teampreview=str(n) in line
        p.generator.manual_seed(seed+1_000_000_000)
        return tuple(map(int,line))
    with patch.object(match.opponent,"preview",custom):
        match.reset(own,foe,sim,seat,preview="native")


@torch.no_grad()
def roots(i):
    own,foe,seat,op,seed,sim,prior,play,m=make(i)
    reset(m,own,foe,sim,seat,None)
    native=m.opponent.lineup
    lineup=m.lineup
    _,root=data.snapshot(m,play,0)
    if root is None or len(root["actions"])<4:
        data.league.v1.save(RUN/"roots"/f"{i}.json",dict(index=i,eligible=False,reason="fewer than four public search proposals"))
        return
    sheets=Teambuilder.parse_showdown_team(team_text(foe))
    names=[to_id_str(p.species or p.nickname) for p in sheets]
    options=[];mass=[]
    for pair in combinations([str(k) for k in range(1,7) if str(k) not in native[:2]],2):
        if set(pair)==set(native[2:]):
            continue
        lineup_names=[names[int(n)-1] for n in native[:2]+"".join(pair)]
        weight=1+sum((set(s)==set(lineup_names))*(1+2*(set(s[:2])==set(lineup_names[:2]))) for s in prior["lineups"])
        options.append(native[:2]+"".join(pair));mass.append(weight)
    assert len(options)==5
    alt=np.random.default_rng([87423,sim]).choice(options,p=np.asarray(mass)/sum(mass)).item()
    reset(m,own,foe,sim,seat,alt)
    _,copy_root=data.snapshot(m,play,0)
    assert m.lineup==lineup and m.opponent.lineup==alt
    if copy_root is None or root["digest"]!=copy_root["digest"]:
        data.league.v1.save(RUN/"roots"/f"{i}.json",dict(index=i,eligible=False,reason="changed public observation or search availability"))
        return
    assert root["orders"]==copy_root["orders"]
    np.testing.assert_allclose(root["base"],copy_root["base"],atol=1e-8)
    orders=root["actions"].tolist()
    actual=orders[int(np.argmax(root["base"]))]
    idx,rect=earlier.select(orders,root["base"],actual)
    data.league.v1.save(RUN/"roots"/f"{i}.json",dict(index=i,eligible=True,own=Path(own).stem,foe=Path(foe).stem,
        sim=sim,seat=seat,op=op,seed=seed,native=native,alternative=alt,lineup=lineup,digest=root["digest"],
        opponent_sheet=names,alternative_options=options,alternative_mass=mass,rectangle=rect,orders=[root["orders"][k] for k in idx],
        actions=[orders[k] for k in idx],base=[root["base"][k] for k in idx]))


@torch.no_grad()
def play_draw(task):
    i,world,d=task
    r=data.read(RUN/"roots"/f"{i}.json")
    own,foe,seat,op,seed,sim,prior,play,m=make(i)
    key=hashlib.sha256(f"paired-unseen-bench-{sim}-{d}".encode()).digest()
    results=[]
    for col,a in enumerate(r["actions"]):
        reset(m,own,foe,sim,seat,None if world=="native" else r["alternative"])
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r[world])
        assert data.digest(m.obs())==r["digest"]
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        m.opponent.generator.manual_seed(sim+97622313+d*765019)
        done,reward=m.step(a)
        while not done:
            done,reward=m.step(play(m,m.view,batch_obs(m.obs())))
        results.append((1+reward)/2)
    data.league.v1.save(RUN/"terminal"/f"{i}-{world}-{d}.json",dict(index=i,world=world,draw=d,score=results))


def report():
    rows=[]
    for i in fixtures():
        row=data.read(RUN/"roots"/f"{i}.json")
        worlds={name:np.asarray([data.read(RUN/"terminal"/f"{i}-{name}-{d}.json")["score"] for d in range(4)])
                for name in ("native","alternative")}
        folds=[]
        for learn in combinations(range(4),2):
            a,b=learn
            test=[d for d in range(4) if d not in learn]
            for own,other in (("native","alternative"),("alternative","native")):
                x,y=worlds[own],worlds[other]
                choose=int(x[[a,b]].mean(0).argmax())
                across=int(y[[a,b]].mean(0).argmax())
                mixed=[int(((x[j]+y[k])/2).argmax()) for j,k in ((a,b),(b,a))]
                z=x[test].mean(0)
                folds.append([z[choose]-z[0],z[across]-z[0],z[mixed].mean()-z[0],z[choose]-z[across],z[choose]-z[mixed].mean()])
        row["measures"]=np.mean(folds,axis=0).tolist()
        row["outcomes"]={k:v.tolist() for k,v in worlds.items()}
        rows.append(row)
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    result=np.zeros(5);boot=np.zeros((20000,5))
    rng=np.random.default_rng(842987)
    for op,w in weights.items():
        x=np.array([r["measures"] for r in rows if r["op"]==op])
        result+=w*x.mean(0);boot+=w*x[rng.integers(0,len(x),(len(boot),len(x)))].mean(1)
    names=("true_world","other_world","mixed_worlds","true_minus_other","true_minus_mixed")
    metric={n:dict(gain=float(result[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,n in enumerate(names)}
    data.league.v1.save(OUT/"results.json",dict(metrics=metric,terminal_games=len(rows)*2*4*4,fixtures=rows))
    print(metric,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("roots","terminal"))
    ap.add_argument("--jobs",type=int,default=8)
    args=ap.parse_args()
    data.probe.init()
    with patch.object(data.probe,"RUN",RUN):
        bridge=data.probe.write_bridge()
    ids=[r["spec"][0] for r in pool()]
    data.league.write_locked(OUT/"inputs.json",dict(candidate_fixtures=ids,hashes={str(p.relative_to(data.league.ROOT)):data.league.v1.filehash(p) for p in
        (Path(__file__),OUT/"protocol.md",bridge,data.OUT/"data-inputs.json",Path(earlier.__file__))}))
    if args.stage=="roots":
        work=[i for i in ids if not (RUN/"roots"/f"{i}.json").exists()]
    else:
        work=[(i,w,d) for i in fixtures() for w in ("native","alternative") for d in range(4)
              if not (RUN/"terminal"/f"{i}-{w}-{d}.json").exists()]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.probe.init) as pool:
        for n,_ in enumerate(pool.map(roots if args.stage=="roots" else play_draw,work),1):
            if n%16==0 or n==len(work):print(n,"/",len(work),flush=True)
    if args.stage=="terminal":report()

