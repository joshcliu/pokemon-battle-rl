"""Fit a public search rule to paired terminal returns, conditioning on the first proposal."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_terminal_leaf_values as leaf
import train_mb_ppo_alternative_moves as outside

study,data,league=leaf.parent,leaf.data,leaf.league
NAME="sketch5-mb-world-risk-ppo"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ARM="riskweightedoutsideppo"
GRID=(0.,.25,.50,.75)
DEPTH=np.array(leaf.ei.CONFIGS[leaf.ei.MODE][2])


def matrix():
    src=data.read(study.OUT/"inputs.json")["matrix"]
    past=[src,study.base.matrix(),data.read(study.base.labels.OUT/"inputs.json")["matrix"],data.fixture_bank(),data.old.pick_fixtures(),
          study.exp.inputs()["matrix"],data.read(study.exp.games.OUT/"inputs.json")["matrix"],data.read(study.exp.previous.OUT/"inputs.json")["matrix"],
          data.read(study.base.labels.games.study.OUT/"inputs.json")["matrix"],data.read(study.base.labels.games.study.prior.OUT/"inputs.json")["matrix"]]
    used={tuple(sorted((r["own"],r["foe"]))) for group in past for r in group}
    teams=sorted({r[k] for r in data.fixture_bank() if r["validation"] for k in ("own","foe")})
    rng=np.random.default_rng(145237061);rows=[]
    for i in range(len(src)//2):
        while True:
            a,b=rng.choice(teams,2,replace=False).tolist();q=tuple(sorted((a,b)))
            if q not in used:break
        used.add(q)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            rows.append(dict(src[2*i+j],own=own,foe=foe,sim=1409150000+59*i+j))
    return rows


def path(r):return RUN/"anchor"/f"{r['index']}.json"


@torch.no_grad()
def anchor(r):
    if path(r).exists():return
    board=data.load_gzip(study.rootfile(r))["board"]
    policy=study.base.previous.reply.policy(r["seed"],study.PARENT,r["own"],r["foe"],{})
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for step in board["prefix"]:m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==r["digest"]
        info={}
        def record(*args):
            res=data.ORIGINAL_PLANNER(*args);assert res["action"]==r["actions"][0] and res["worlds"]==8
            info.update(anchor=res["pairs"][res["ids"][0]].tolist(),value=float(res["values"][0]))
            return res
        with patch.object(league,"plan",record):policy(m,m.view,data.batch_obs(m.obs()))
        league.write_locked(path(r),dict(index=r["index"],digest=r["digest"],**info))
    finally:m.battle.close()


def collect(jobs):
    files=[Path(__file__),OUT/"protocol.md",leaf.OUT/"features.json",study.OUT/"inputs.json",study.OUT/"boards.json"]
    rows=data.read(study.OUT/"boards.json");valid={r["index"] for r in data.read(leaf.OUT/"features.json") if r["used"]}
    rows=[r for r in rows if r["index"] in valid]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix(),hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))
    study.exp.pool(anchor,[r for r in rows if not path(r).exists()],jobs)
    league.write_locked(OUT/"anchors.json",[data.read(path(r)) for r in rows])


def summarize_worlds(q,anchor_value):
    # Each row is one hidden-world/reply scenario for all actions, after the public three-turn backup.
    ordered=np.sort(q,axis=0);mu=q.mean(0)
    if anchor_value>=.5:return mu,ordered[:2].mean(0)-mu,np.zeros_like(mu)
    return mu,np.zeros_like(mu),ordered[-2:].mean(0)-mu


def frame(r):
    p=data.load_gzip(leaf.path(r));a=data.read(path(r));assert a["digest"]==r["digest"]==p["digest"]
    z=p["z"].astype(float);prob=np.where(p["terminal"]>=0,p["terminal"],1/(1+np.exp(-z)))
    world=prob@DEPTH
    if a["anchor"] in r["actions"]:np.testing.assert_allclose(world[:,r["actions"].index(a["anchor"])].mean(),a["value"],atol=1e-7,rtol=0)
    return summarize_worlds(world,a["value"])


def value(f,lo,hi):return f[0]+lo*f[1]+hi*f[2]


def fit():
    returns={r["index"]:np.asarray(r["scores"],float) for r in data.read(study.OUT/"returns.json")["rows"]}
    anchors={r["index"] for r in data.read(OUT/"anchors.json")}
    rows=[]
    for r in data.read(study.OUT/"boards.json"):
        if r["index"] not in anchors:continue
        rows.append(dict(**r,frame=frame(r),y=returns[r["index"]]))
    w=data.read(league.OUT/"weights.json")["weights"]
    rr=[r for r in rows if not r["validation"]];params={}
    grid=sorted(((lo,hi) for lo in GRID for hi in GRID),key=lambda t:(sum(t),*t))
    for s in data.SEEDS:
        rng=np.random.default_rng(194650+s);weights=rng.exponential(size=len(rr))
        for o,target in w.items():
            mask=np.array([r["op"]==o for r in rr]);weights[mask]*=target/weights[mask].sum()
        gains=[]
        for lo,hi in grid:
            y=[]
            for r in rr:
                z=value(r["frame"],lo,hi);p=np.exp((z-z.max())/.04);p/=p.sum()
                y.append(float(p@r["y"][:4].mean(0)))
            gains.append(weights@y)
        j=next(i for i,g in enumerate(gains) if g>=max(gains)-1e-12)
        params[s]=grid[j]
    league.write_locked(OUT/"models.json",{s:dict(low=lo,high=hi) for s,(lo,hi) in params.items()})
    stats={};rng=np.random.default_rng(7298052)
    for held,label in ((False,"unused_fitting"),(True,"held")):
        grp=[r for r in rows if r["validation"]==held];values=[]
        for r in grp:
            a=int(r["frame"][0].argmax());b=int(value(r["frame"],*params[r["seed"]]).argmax())
            draws=r["y"] if held else r["y"][4:]
            values.append([(draws[:,b]-draws[:,a]).mean(),float(b!=a)])
        mean=np.zeros(2);boot=np.zeros((24000,2))
        for o,target in w.items():
            x=np.array([v for r,v in zip(grp,values,strict=True) if r["op"]==o]);mean+=target*x.mean(0)
            boot+=target*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        stats[label]=dict(delta=float(mean[0]),interval=np.quantile(boot[:,0],[.025,.975]).tolist(),changed=float(mean[1]),boards=len(grp))
    passed=stats["unused_fitting"]["delta"]>0 and stats["held"]["delta"]>=.005-1e-12
    league.write_locked(OUT/"branches.json",dict(**stats,passed=bool(passed)));print(stats,passed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("collect","fit"));p.add_argument("--jobs",type=int,default=16)
    a=p.parse_args();data.init()
    if a.stage=="collect":collect(a.jobs)
    else:fit()

