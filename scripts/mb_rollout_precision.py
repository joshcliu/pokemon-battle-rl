"""Compare breadth and precision with an identical native rollout budget."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import torch

import mb_interaction_prioritized_heads as broad

previous, pilot = broad.previous, broad.pilot
data, league, s = broad.data, broad.league, broad.s
NAME = "sketch5-mb-rollout-precision"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
BASE, WIDE = broad.BASE, broad.JOINT
LOW, DEEP, PROPOSER = "subsetthreedrawjoint", "precisetwelvedrawjoint", "precisetwelvedrawproposer"
ARMS = BASE, WIDE, LOW, DEEP, PROPOSER
HOLD = range(32,38)


def menus(board):
    return {tuple(a) for menu in board["actions"] for a in menu}


def select_training(rows):
    rng = np.random.default_rng(71382031)
    counts = {r["index"]:len(menus(data.load_gzip(broad.fit_board(r["index"])))) for r in rows}
    by_seed = {seed:sum(counts[r["index"]] for r in rows if r["seed"]==seed) for seed in data.SEEDS}
    assert len(rows)==256 and sum(by_seed.values())==725
    quotas = {seed:total//4 for seed,total in by_seed.items()}
    order = sorted(data.SEEDS,key=lambda k:(-(by_seed[k]%4),k))
    for k in order[:181-sum(quotas.values())]:
        quotas[k]+=1
    chosen=[]
    for seed in data.SEEDS:
        groups=[[r for r in rows if r["seed"]==seed and r["op"]==op] for op in league.OPPONENTS]
        for attempt in range(10000):
            trial=[]
            for op,group in zip(league.OPPONENTS,groups,strict=True):
                trial.extend(group[i] for i in rng.choice(len(group),5 if op in league.OLD else 2,replace=False))
            if sum(counts[r["index"]] for r in trial)==quotas[seed]:
                chosen.extend(trial)
                break
        else:
            raise ValueError(f"Unable to match physical move budget for seed {seed}")
    assert len(chosen)==64 and sum(counts[r["index"]] for r in chosen)==181
    extra=min((r for r in chosen if counts[r["index"]]==3),
              key=lambda r:(4*quotas[r["seed"]]-by_seed[r["seed"]],s.digest("precision-thirteenth",r["index"])))["index"]
    return sorted(chosen,key=lambda r:r["index"]),extra,by_seed


def validation_matrix(template):
    bank=set(data.read(s.OUT/"inputs.json")["validation_teams"])
    used=set()
    used_pairs=set()
    for file in sorted(data.ROOT.glob("results/sketch5-mb-*/inputs.json")):
        if file.parent==OUT:
            continue
        doc=data.read(file)
        if not isinstance(doc,dict):
            continue
        for key in ("matrix","cases"):
            block=doc.get(key)
            if not isinstance(block,list):
                continue
            for r in block:
                if isinstance(r,dict) and r.get("own") in bank and r.get("foe") in bank:
                    pair=tuple(sorted((r["own"],r["foe"])))
                    used_pairs.add(pair)
                    used.add((r.get("seed"),r.get("op"),pair))
    all_pairs=sorted(combinations(sorted(bank),2))
    rng=np.random.default_rng(34993175)
    matrix=[]; assigned=set(); fresh=0
    for i in range(128):
        src=template[(i%64)*2]
        choices=[p for p in all_pairs if p not in assigned and (src["seed"],src["op"],p) not in used]
        new=[p for p in choices if p not in used_pairs]
        pool=new or choices
        pair=pool[rng.integers(len(pool))];assigned.add(pair);fresh+=int(pair not in used_pairs)
        a,b=pair if rng.integers(2) else pair[::-1]
        for direction,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(template[(i%64)*2+direction],index=i,panel=i//64,own=own,foe=foe,sim=1994000000+37*i+direction))
    assert len(assigned)==128 and len(matrix)==256
    dev=data.read(league.v1.OUT/"development.json")
    final=data.read(league.v1.OUT/"rosters.json")
    sets=[bank,set(data.read(s.OUT/"inputs.json")["training_teams"]),set(dev["a"]+dev["b"]),set(final["test_a"]+final["test_b"])]
    checks=[{league.v1.filehash(data.ROOT/p) for p in g} for g in sets]
    assert all(not x.intersection(y) for x,y in combinations(checks,2))
    return matrix,fresh


def lock():
    source=data.read(broad.OUT/"inputs.json")
    rows,extra,by_seed=select_training(source["training"])
    matrix,fresh=validation_matrix(source["matrix"])
    refs=[Path(__file__),OUT/"protocol.md",broad.OUT/"inputs.json",broad.OUT/"boards.json",
          Path(previous.__file__),Path(pilot.__file__),league.OUT/"weights.json"]
    for seed in data.SEEDS:
        refs.append(broad.OUT/"models"/f"{previous.JOINT}-{seed}.json")
    for r in source["training"]:
        refs.extend((broad.fit_board(r["index"]),broad.fit_target(r["index"])))
    league.write_locked(OUT/"inputs.json",dict(training=rows,matrix=matrix,extra_board=extra,new_pairs=fresh,
        wide_moves_by_seed=by_seed,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def drawpath(i,d):
    return RUN/"draws"/f"{i}-{d}.json"


@lru_cache(maxsize=100)
def source_board(i):
    board=data.load_gzip(pilot.boardpath(i))["board"]
    if board is None:
        b=data.load_gzip(pilot.old.episode_path(pilot.old.BRANCH,0,i))["board"]
        board=dict(b,actions=data.load_gzip(previous.board_path(i))["actions"])
    pack=data.load_gzip(broad.fit_board(i))
    assert board["digest"]==pack["digest"] and board["actions"]==pack["actions"]
    return board


def run_draw(job):
    r,d=job
    i=r["index"]
    dest=drawpath(i,d)
    if dest.exists():
        return
    board=source_board(i)
    key=s.digest("onpolicy-credit-ending",0,i,board["frame"],d)
    seed=int.from_bytes(key[8:12],"little")
    with patch.object(data.old.probe,"RUN",s.RUN):
        m=data.old.probe.branch_match()
    m.opponent=s.players()[1]
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    player=pilot.old.Player(r["seed"],pilot.old.BRANCH,0,r["own"],r["foe"],{})
    scores={}
    for action in sorted(menus(board)):
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for turn in board["prefix"]:
            m.battle.step(turn["choices"])
        assert m.battle.turn==board["turn"] and data.old.digest(m.obs())==board["digest"]
        m.requests=len(board["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        torch.manual_seed(seed)
        m.opponent.generator.manual_seed(seed)
        player.rng=np.random.default_rng(seed)
        done,reward=m.step(list(action))
        while not done:
            done,reward=m.step(player.act(m,m.view,data.batch_obs(m.obs()))[0])
        scores[action]=(1+reward)/2
    result=[[scores[tuple(a)] for a in menu] for menu in board["actions"]]
    if d==0:
        assert result==data.read(broad.fit_target(i))["draws"][0],i
    league.write_locked(dest,dict(index=i,draw=d,digest=board["digest"],games=len(scores),scores=result))


def collect(stage,jobs):
    spec=data.read(OUT/"inputs.json")
    rows=spec["training"]
    if stage=="parity":
        tasks=[(next(r for r in rows if r["seed"]==k and r["op"]==op),0) for k in data.SEEDS for op in league.OPPONENTS]
    else:
        tasks=[(r,d) for r in rows for d in (HOLD if stage=="held" else range(3,13 if r["index"]==spec["extra_board"] else 12))]
    rng=np.random.default_rng(531845)
    missing=[tasks[i] for i in rng.permutation(len(tasks)) if not drawpath(tasks[i][0]["index"],tasks[i][1]).exists()]
    s.old.exp.pool(run_draw,missing,jobs)
    records=[data.read(drawpath(r["index"],d)) for r,d in tasks]
    assert all(v["index"]==r["index"] and v["draw"]==d for (r,d),v in zip(tasks,records,strict=True))
    league.write_locked(OUT/(stage+"-counts.json"),dict(boards=len({r["index"] for r,d in tasks}),draws=len(tasks),
        games=sum(v["games"] for v in records)))
    print(stage,len(tasks),"board draws,",sum(v["games"] for v in records),"terminal games",flush=True)


def targets(i):
    return RUN/"targets"/f"{i}.json"


def modelpath(arm,k):
    return OUT/arm/"models"/f"{previous.JOINT}-{k}.json"


def fit(arm):
    spec=data.read(OUT/"inputs.json");rows=spec["training"]
    treatment=OUT/arm
    league.write_locked(treatment/"inputs.json",dict(training=rows))
    if arm==DEEP:
        total=0
        for r in rows:
            i=r["index"]
            source=data.read(broad.fit_target(i));ds=list(source["draws"])
            ds.extend(data.read(drawpath(i,d))["scores"] for d in range(3,13 if i==spec["extra_board"] else 12))
            ct=len(menus(data.load_gzip(broad.fit_board(i))))
            total+=len(ds)*ct
            league.write_locked(targets(i),dict(index=i,digest=source["digest"],draws=ds,extra=(len(ds)-3)*ct))
        assert total==2175 and data.read(OUT/"training-counts.json")["games"]==1632
    with patch.object(previous,"OUT",treatment),patch.object(previous,"board_path",broad.fit_board),patch.object(previous,"target_path",targets if arm==DEEP else broad.fit_target):
        for k in data.SEEDS:
            previous.fit(k)


def policy(k,arm,own,foe,audit):
    if arm in (BASE,WIDE):
        return broad.policy(k,arm,own,foe,audit)
    player=previous.Player(k,own,foe,BASE,audit)
    player.arm=previous.PROPOSE if arm==PROPOSER else previous.JOINT
    state=data.read(modelpath(DEEP if arm==PROPOSER else arm,k))
    player.params=(np.array(state["proposal"],np.float32),np.array(state["chooser"],np.float32))
    return lambda m,v,obs:player.play(m,v,obs)[0]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","parity","training","held","fit-low","fit-deep"))
    p.add_argument("--jobs",type=int,default=32)
    arg=p.parse_args()
    data.init()
    if arg.stage=="lock":
        lock()
    elif arg.stage.startswith("fit-"):
        fit(LOW if arg.stage=="fit-low" else DEEP)
    else:
        collect(arg.stage,arg.jobs)

