"""Measure a native one-transition control variate for paired terminal win targets."""
import argparse
from itertools import combinations
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import torch
from pokemon_rl.rewards import public_board

import mb_staged_joint_credit as joint

m,c,p,data,league,s=joint.m,joint.c,joint.p,joint.data,joint.league,joint.s
NAME="sketch5-mb-joint-credit-variance"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
CHEAP=tuple(range(110,126))


def lock():
    source=data.read(m.OUT/"inputs.json")["training"]
    groups={"fit":[],"check":[]};replay=[]
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            rows=sorted((r for r in source if (r["seed"],r["op"])==(k,op)),key=lambda r:s.digest("native-cv-fold",r["index"]))
            assert len(rows)%2==0
            groups["fit"].extend(rows[::2]);groups["check"].extend(rows[1::2]);replay.append(rows[0]["index"])
    assert len(groups["fit"])==len(groups["check"])==64
    refs=[Path(__file__),Path(m.__file__),OUT/"protocol.md",m.OUT/"inputs.json",league.OUT/"weights.json"]
    for r in source:
        refs.append(m.rootfile(r["index"]))
        refs.extend(m.drawpath(r["index"],d) for d in m.DRAWS)
    league.write_locked(OUT/"inputs.json",dict(**groups,replay=replay,hashes=joint.manifest(refs)))


def path(i,d):
    return RUN/"afterstates"/f"{i}-{d}.json"


def collect(job):
    r,d,verify=job;i=r["index"]
    b=p.source_board(i);root=data.load_gzip(m.rootfile(i))
    assert b["digest"]==root["digest"]
    orders=list(dict.fromkeys(tuple(a) for menu in root["actions"] for a in menu))
    key=s.digest("onpolicy-credit-ending",0,i,b["frame"],d)
    seed=int.from_bytes(key[8:12],"little")
    # The native endpoint generator uses an independently installed opponent on its branch match.
    with patch.object(data.old.probe,"RUN",s.RUN):
        match=data.old.probe.branch_match()
    match.opponent=s.players()[1]
    league.league_opponent(match,r["op"],r["own"],r["foe"])
    continuation=m.Incumbent(r["seed"],p.pilot.old.BRANCH,0,r["own"],r["foe"],{})
    feats=[]
    for j,act in enumerate(orders):
        match.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (match.lineup,match.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for t in b["prefix"]:match.battle.step(t["choices"])
        match.requests=len(b["prefix"])
        assert data.old.digest(match.obs())==b["digest"] and match.battle.turn==b["turn"]
        match.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        torch.manual_seed(seed);match.opponent.generator.manual_seed(seed)
        done,y=match.step(list(act))
        hp,foe_ko=public_board(match.view)
        net_ko=foe_ko-sum(mon.fainted for mon in match.view.team.values())/4
        feats.append([hp,net_ko,y if done else 0])
        if verify and j==0:
            while not done:done,y=match.step(continuation.act(match,match.view,data.batch_obs(match.obs()))[0])
            assert (1+y)/2==data.read(m.drawpath(i,d))["scores"][0][0]
    league.write_locked(path(i,d),dict(index=i,draw=d,digest=b["digest"],orders=orders,features=feats,verified=verify))


def collect_group(group,jobs):
    cfg=data.read(OUT/"inputs.json")
    tasks=[(r,d,r["index"] in cfg["replay"] and d==m.DRAWS[0]) for r in cfg[group]
           for d in (tuple(m.DRAWS) if group=="fit" else (*m.DRAWS,*CHEAP)) if not path(r["index"],d).exists()]
    rng=np.random.default_rng(1281117)
    s.old.exp.pool(collect,[tasks[j] for j in rng.permutation(len(tasks))],jobs)


def observations(r,extra=False):
    i=r["index"];root=data.load_gzip(m.rootfile(i));acts=root["actions"]
    orders=list(dict.fromkeys(tuple(a) for menu in acts for a in menu));x=[];y=[]
    for d in (*m.DRAWS,*(CHEAP if extra else ())):
        rec=data.read(path(i,d))
        assert (rec["index"],rec["draw"],rec["digest"])==(i,d,root["digest"]) and list(map(tuple,rec["orders"]))==orders
        z=np.array(rec["features"]);x.append(z-z[:1])
        if d in m.DRAWS:
            label=data.read(m.drawpath(i,d));lookup={}
            assert label["digest"]==root["digest"]
            for menu,values in zip(acts,label["scores"],strict=True):
                for a,v in zip(menu,values,strict=True):assert lookup.setdefault(tuple(a),v)==v
            raw=np.array([lookup[a] for a in orders]);y.append(raw-raw[:1])
    return np.array(x),np.array(y),orders


def coefficients():
    cfg=data.read(OUT/"inputs.json");rows=cfg["fit"]
    weights=data.read(league.OUT/"weights.json")["weights"];xx=[];yy=[];ww=[]
    for r in rows:
        x,y,_=observations(r);x=x[:,1:];y=y[:,1:]
        if not y.size:continue
        xx.extend((x-x.mean(0)).reshape(-1,3));yy.extend((y-y.mean(0)).ravel())
        ww.extend([weights[r["op"]]/sum(z["op"]==r["op"] for z in rows)/y.size]*y.size)
    x=np.array(xx);y=np.array(yy);w=np.array(ww);w/=w.sum()
    scale=np.sqrt(w@np.square(x)).clip(.001);z=x/scale
    beta=np.linalg.solve((z.T*w)@z+.001*np.eye(3),z.T@(w*y))/scale
    league.write_locked(OUT/"coefficients.json",dict(beta=beta.tolist(),contrasts=len(y),training_boards=len(rows)))


def assess():
    cfg=data.read(OUT/"inputs.json")
    assert all(league.v1.filehash(data.ROOT/file)==sha for file,sha in cfg["hashes"].items())
    weights=data.read(league.OUT/"weights.json")["weights"]
    beta=np.array(data.read(OUT/"coefficients.json")["beta"])
    rows=[];partial=0;covered=0
    for r in cfg["check"]:
        x,y,orders=observations(r,extra=True);ex=x[4:].mean(0);x=x[:4]
        partial+=len(orders)*len(CHEAP);z=np.zeros(4)
        if len(orders)>1:
            covered+=1
            for half in combinations(range(4),2):
                a=list(half);others=sorted(set(range(4))-set(a))
                actual=y[others].mean(0);raw=y[a].mean(0);adjust=raw-(x[a].mean(0)-ex)@beta
                for j,est in enumerate((raw,adjust)):
                    z[j]+=np.square((est-actual)[1:]).mean()/6
                    z[2+j]+=actual[est.argmax()]/6
        rows.append(dict(**r,orders=len(orders),metrics=z.tolist()))
    rng=np.random.default_rng(632081);point=np.zeros(4);boots=np.zeros((16000,4))
    for op,w in weights.items():
        group=np.array([r["metrics"] for r in rows if r["op"]==op])
        point+=w*group.mean(0);boots+=w*group[rng.integers(len(group),size=(len(boots),len(group)))].mean(1)
    effects={}
    for name,j in (("mse",0),("selected_gain",2)):
        effects[name]=dict(delta=float(point[j+1]-point[j]),interval=np.quantile(boots[:,j+1]-boots[:,j],[.025,.975]).tolist())
    passed=bool(effects["mse"]["delta"]<0 and effects["selected_gain"]["delta"]>0)
    assert sum(data.read(path(i,m.DRAWS[0]))["verified"] for i in cfg["replay"])==20
    league.write_locked(OUT/"diagnostic.json",dict(rows=rows,points=point.tolist(),contrasts=effects,additional_native_steps=partial,
                        passed=passed,eligible=covered,replays=20))
    fmt=lambda q,scale:f"{q['delta']*scale:+.4f} [{q['interval'][0]*scale:+.4f}, {q['interval'][1]*scale:+.4f}]"
    md=["# Can a native first turn reduce noise in joint training?","",
        "The estimator predicts how much the same simulated turn's HP change, knockouts and immediate finish explain fluctuations in final win score. It uses the expected one-turn signal from independent cheap draws to correct a two-ending estimate. Training and evaluation each used 64 separate positions on training rosters. The outcome being estimated is still terminal match score.","",
        "| Estimate | Paired squared error against independent endings | Gain from its selected move on other endings, points |","|---|---:|---:|",
        f"| Two terminal draws | {point[0]:.5f} | {100*point[2]:+.2f} |",f"| Same two endings and native one-turn correction | {point[1]:.5f} | {100*point[3]:+.2f} |","",
        f"The paired error difference was {fmt(effects['mse'],1)}. The change in the independently scored move gain was {fmt(effects['selected_gain'],100)} points. The correction used {partial:,} extra one-transition samples. Median value and full-game policy performance are separate questions.","",
        f"All 20 matched terminal replay checks passed. {covered} of 64 evaluation positions had multiple physical moves. The prespecified screen for fitting a downstream policy **{'passed' if passed else 'did not pass'}**. The paired bootstrap resamples whole boards within opponent. Neither the shifted panel nor any reserve game enters this diagnostic.","",
        "[Protocol](protocol.md) · [Each board and both lineups](diagnostic.json) · [Fitted coefficients](coefficients.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("lock","fit-data","check-data","coefficients","assess"))
    a.add_argument("--jobs",type=int,default=16);v=a.parse_args();data.init()
    if v.stage.endswith("-data"):collect_group(v.stage.split("-")[0],v.jobs)
    else:{"lock":lock,"coefficients":coefficients,"assess":assess}[v.stage]()

