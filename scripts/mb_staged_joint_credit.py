"""Reconstruct matched shortlist counterfactuals for the blinded staged-training test."""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_contextual_move_critic as fit

c, m, data, league, s = fit.study, fit.model, fit.data, fit.league, fit.s
p = c.p
NAME = "sketch5-mb-staged-joint-credit"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME


def manifest(paths):
    return {str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in paths}


def lock():
    original = data.read(c.OUT/"inputs.json")
    refs = [c.OUT/"inputs.json", OUT/"protocol.md", Path(__file__), Path(c.__file__), Path(fit.__file__),
            data.ROOT/"scripts/train_mb_staged_joint_credit.py", data.ROOT/"scripts/eval_mb_staged_joint_credit.py"]
    groups = [set(c.pair(r) for r in original[key]) for key in ("archive","training","held","matrix")]
    assert all(not left.intersection(right) for j,left in enumerate(groups) for right in groups[j+1:])
    league.write_locked(OUT/"inputs.json",dict(**{k:original[k] for k in ("archive","training","held","matrix")},hashes=manifest(refs)))


def rootpath(i):
    return RUN/"roots"/f"{i}.pkl.gz"


def extra(i,d):
    return RUN/"additional"/f"{i}-{d}.json"


def root(row):
    i=row["index"]
    b=c.source_board(i)
    match=data.Match(independent=True)
    try:
        league.league_opponent(match,row["op"],row["own"],row["foe"])
        player=p.previous.Player(row["seed"],row["own"],row["foe"],c.BASE,{})
        match.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        assert (match.lineup,match.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        for step in b["prefix"]:match.battle.step(step["choices"])
        assert data.old.digest(match.obs())==b["digest"] and match.battle.turn==b["turn"]
        raw=data.batch_obs(match.obs())
        packets=[]
        for j in range(3):
            with torch.random.fork_rng(devices=[]):
                action,packet=m.observe(player,match,match.view,raw,forced=j)
                assert packet and action==packet["actions"][0]
                latent=c.contextual(raw,match.view,packet["actions"])
            packets.append(dict(packet,latent=latent))
        assert packets[0]["actions"]==b["actions"][0]
        np.testing.assert_allclose(packets[0]["features"],b["public"][0],atol=1e-6)
        np.testing.assert_allclose(packets[0]["latent"],b["latent"][0],atol=1e-6)
        for q in packets[1:]:np.testing.assert_allclose(q["p"],packets[0]["p"],atol=1e-6)
        data.save_gzip(rootpath(i),dict(digest=b["digest"],p=packets[0]["p"],actions=[q["actions"] for q in packets],
                      public=np.stack([q["features"] for q in packets]),latent=np.stack([q["latent"] for q in packets]),
                      prior=np.stack([q["prior"] for q in packets])))
    finally:
        match.battle.close()


def roots(jobs):
    rows=data.read(c.OUT/"held-boards.json")
    s.old.exp.pool(root,[r for r in rows if r["eligible"] and not rootpath(r["index"]).exists()],jobs)
    checks={}
    for r in rows:
        if r["eligible"]:
            checks.setdefault((r["seed"],r["op"]),r["index"])
            assert rootpath(r["index"]).exists()
    league.write_locked(OUT/"held-roots.json",dict(eligible=sum(r["eligible"] for r in rows),replay_indices=sorted(checks.values())))


def selected_orders(i,d):
    original=c.source_board(i)
    b=data.load_gzip(rootpath(i))
    known=set(map(tuple,original["actions"][0]))
    unseen=sorted({tuple(a) for menu in b["actions"] for a in menu}-known)
    check=i in data.read(OUT/"held-roots.json")["replay_indices"] and d==c.HELD_DRAWS[0]
    return ([tuple(original["actions"][0][0])] if check else [])+unseen


def draw(job):
    r,d=job
    i=r["index"]
    orders=selected_orders(i,d)
    if not orders:
        league.write_locked(extra(i,d),dict(index=i,draw=d,digest=c.source_board(i)["digest"],games=0,scores=[[]]))
        return
    def branch_board(key):
        assert key==i
        return dict(c.source_board(i),actions=[[list(a) for a in orders]])
    with (patch.object(p,"source_board",branch_board),patch.object(p,"drawpath",extra),
          patch.object(p.pilot.old,"Player",m.Incumbent)):
        p.run_draw(job)


def payoff(i):
    b=data.load_gzip(rootpath(i))
    base=c.source_board(i)
    tables=[]
    for d in c.HELD_DRAWS:
        old=data.read(c.drawpath(i,d))
        ex=data.read(extra(i,d))
        assert all((r["digest"],r["index"],r["draw"])==(b["digest"],i,d) for r in (old,ex))
        scores=dict(zip(map(tuple,base["actions"][0]),old["scores"][0],strict=True))
        orders=selected_orders(i,d)
        assert ex["games"]==len(orders)
        for order,value in zip(orders,ex["scores"][0],strict=True):
            assert scores.setdefault(order,value)==value
        assert all(v in (0,.5,1) for v in scores.values())
        tables.append([[scores[tuple(a)] for a in menu] for menu in b["actions"]])
    return np.asarray(tables)


def endings(jobs):
    rows=data.read(c.OUT/"held-boards.json")
    tasks=[(r,d) for r in rows if r["eligible"] for d in c.HELD_DRAWS]
    todo=[t for t in tasks if not extra(t[0]["index"],t[1]).exists()]
    rng=np.random.default_rng(5163064)
    s.old.exp.pool(draw,[todo[i] for i in rng.permutation(len(todo))],jobs)
    for r in rows:
        if r["eligible"]:assert payoff(r["index"]).shape==(6,3,4)
    league.write_locked(OUT/"endings.json",dict(eligible=sum(r["eligible"] for r in rows),draws=len(tasks),
        original=data.read(c.OUT/"held-counts.json")["native_endings"],new_and_checks=sum(data.read(extra(r["index"],d))["games"] for r,d in tasks),
        checks=len(data.read(OUT/"held-roots.json")["replay_indices"])))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("lock","roots","endings"));ap.add_argument("--jobs",type=int,default=30)
    args=ap.parse_args();data.init()
    if args.stage=="lock":lock()
    elif args.stage=="roots":roots(args.jobs)
    else:endings(args.jobs)

