"""Measure terminal credit for competing allied orders against fixed and natural replies."""
import argparse
import hashlib
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_decision_relevance_data as labels
from vgc_posttrain import players

data, league, exp = labels.data, labels.league, labels.exp
NAME = "sketch5-mb-reply-conditioned-returns"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
FROZEN, FOCUS = labels.games.ARM, labels.FOCUS
ACTOR, BOTH = "terminalresponseactor", "terminalresponseandforecast"


def ranked(*parts):
    return hashlib.sha256("|".join(map(str,("terminal-response-v1", *parts))).encode()).digest()


def lock():
    summary = data.read(labels.OUT/"labels.json")
    boards = []
    for held, limits in ((False,(15,15,15,41,42)), (True,(4,4,4,10,10))):
        for op, limit in zip(league.OPPONENTS, limits, strict=True):
            candidates = {}
            for g in summary:
                if g["op"] != op or g["validation"] != held or not g["sensitive"]:
                    continue
                archived = data.load_gzip(labels.path(g,g["rep"]))
                for p in archived["rows"]:
                    if p["changed"]:
                        key = (g["index"],g["rep"],p["request"])
                        candidates.setdefault(g["index"],[]).append((ranked("position",*key),g,p))
            chosen = sorted(candidates,key=lambda i:ranked("fixture",i))[:limit]
            for i in chosen:
                _,g,p = min(candidates[i],key=lambda x:x[0])
                boards.append({k:g[k] for k in ("index","op","seed","own","foe","seat","sim","rep","validation","lineup","opp_lineup")} |
                       dict(request=p["request"],turn=p["turn"],baseline=p["baseline"],informed=p["informed"],
                            actions=[p["actions"][p[k]] for k in ("baseline","informed")],order=p["actual"],forecast_gain=p["gap"]))
    assert len({r["index"] for r in boards}) == len(boards)
    assert all(any(r["op"] == op and r["validation"] == h for r in boards) for op in league.OPPONENTS for h in (False,True))
    files=[Path(__file__), OUT/"protocol.md", labels.OUT/"inputs.json", labels.OUT/"labels.json"]
    with patch.object(data.old.probe,"RUN",RUN):
        files.append(data.old.probe.write_bridge())
    league.write_locked(OUT/"boards.json", dict(rows=boards, hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))
    print(len(boards),"boards",flush=True)


def root_path(r):
    return RUN/"roots"/f"{r['index']}.pkl.gz"


def end_path(r,d):
    return RUN/"terminal"/f"{r['index']}-{d}.json"


@torch.no_grad()
def root(r):
    if root_path(r).exists():return
    old=data.load_gzip(data.filename(r,r["rep"]))
    archived={p["request"]:p for p in old["rows"]}
    historical=data.context.policy(r["seed"],r["own"],r["foe"],"heuristic")
    current=labels.games.policy(r["seed"],FROZEN,r["own"],r["foe"],{})
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
    torch.manual_seed(r["sim"]+700000000)
    for request in range(r["request"]):
        a=historical(m,m.view,data.batch_obs(m.obs()))
        if request in archived:assert a==archived[request]["actor"]
        done,_=m.step(a)
        assert not done
    raw=m.obs()
    assert m.battle.turn==r["turn"] and m.battle.needs_action(m.foe)
    assert current(m,m.view,data.batch_obs(raw))==r["actions"][0]
    result=dict(prefix=m.battle.input_log[2:].copy(),digest=data.old.digest(raw),
                orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in r["actions"]])
    assert r["order"]==archived[r["request"]]["order"]
    data.save_gzip(root_path(r),result)


@torch.no_grad()
def end(task):
    r,draw=task
    if end_path(r,draw).exists():return
    p=data.load_gzip(root_path(r))
    actor=labels.games.policy(r["seed"],FROZEN,r["own"],r["foe"],{})
    with patch.object(data.old.probe,"RUN",RUN):
        m=data.old.probe.branch_match()
    m.opponent=players()[1]
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    original=m.opponent.order
    seed=ranked("branch",r["sim"],r["request"],draw)
    scores={}
    natural=[]
    for mode in ("natural","observed"):
        pair=[]
        for action in r["actions"]:
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for step in p["prefix"]:m.battle.step(step["choices"])
            assert m.battle.turn==r["turn"] and data.old.digest(m.obs())==p["digest"]
            assert m.battle.needs_action(m.foe)
            m.requests=len(p["prefix"])
            m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",seed[:8]))))
            torch.manual_seed(int.from_bytes(seed[8:12],"little"))
            m.opponent.generator.manual_seed(int.from_bytes(seed[8:12],"little"))
            submitted=[]
            def first(view):
                real=original(view)
                if submitted:return real
                submitted.append(real)
                return r["order"] if mode=="observed" else real
            with patch.object(m.opponent,"order",first):
                done,reward=m.step(action)
            assert len(submitted)==1
            natural+=submitted
            while not done:done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
            pair.append((reward+1)/2)
        scores[mode]=pair
    assert len(set(natural))==1
    if natural[0]==r["order"]:assert scores["observed"]==scores["natural"]
    league.write_locked(end_path(r,draw),dict(index=r["index"],draw=draw,digest=p["digest"],orders=p["orders"],
                         observed=r["order"],natural=natural[0],scores=scores))


def run(stage,jobs):
    RUN.mkdir(parents=True,exist_ok=True)
    if stage=="lock":return lock()
    rows=data.read(OUT/"boards.json")["rows"]
    if stage=="roots":return exp.pool(root,[r for r in rows if not root_path(r).exists()],jobs)
    if stage=="smoke":
        for op in league.OPPONENTS:
            r=next(r for r in rows if r["op"]==op)
            root(r);end((r,0))
        return
    tasks=[(r,d) for r in rows for d in range(2)]
    exp.pool(end,[t for t in tasks if not end_path(*t).exists()],jobs)
    samples=[]
    for r in rows:
        ends=[data.read(end_path(r,d)) for d in range(2)]
        assert all(v["index"]==r["index"] and v["draw"]==j for j,v in enumerate(ends))
        samples.append(dict(index=r["index"],draws=ends))
    league.write_locked(OUT/"returns.json",dict(rows=samples,terminal_games=8*len(rows)))
    print(8*len(rows),"completed terminal continuations",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","smoke","roots","end"));p.add_argument("--jobs",type=int,default=26)
    args=p.parse_args();data.init();run(args.stage,args.jobs)

