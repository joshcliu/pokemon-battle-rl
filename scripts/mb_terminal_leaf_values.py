"""Collect projected search positions for matched natural terminal-return supervision."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_ppo_alternative_moves as parent
import mb_midgame_plan as mid

data,league,exp,ei=parent.data,parent.league,parent.exp,parent.ei
NAME="sketch5-mb-terminal-leaf-values"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ORIGINAL,LINEAR,BENCH=parent.PARENT,"terminalleaflinear","terminalleafbench"
EXTRA=("best_bench_damage","bench_ko_fraction","active_threat_to_bench","bench_threat_received","weakest_coverage",
       "average_coverage","one_hit_coverage","bench_health_after_hit","endgame_coverage","endgame_bench_damage")


@functools.lru_cache(maxsize=65536)
def hit(species,moves,defender,ability):
    return max((mid.matchup_hit(species,move,defender,ability) for move in moves),default=0.)


def strength(a,b):
    return min(2.,hit(a["species"],tuple(a["moves"]),b["species"],b["ability"])/max(.125,b["hp"]))


def tactical(pos):
    active=[[p for p in pos[k] if p and p["hp"]>0] for k in ("own","foe")]
    bench=[[p for p in side if p and p["hp"]>0] for side in pos["bench"]]
    def side(k):
        ac,be=active[k],bench[k];en,eb=active[1-k],bench[1-k]
        own=ac+be;foe=en+eb
        def best(group,p):return max((strength(a,p) for a in group),default=0.)
        reserve=[best(be,b) for b in en];danger=[best(en,b) for b in be]
        covered=[best(own,b) for b in foe]
        average=lambda arr:sum(arr)/max(len(arr),1)
        ending=float(len(own)+len(foe)<=4)
        rb=max(reserve,default=0.);wc=min(covered,default=0.)
        return np.array([rb,average([v>=1 for v in reserve]),max([best(ac,b) for b in eb],default=0.),
                         max(danger,default=0.),wc,average(covered),average([v>=1 for v in covered]),
                         sum(b["hp"]*(1-min(v,1)) for b,v in zip(be,danger,strict=True)),ending*wc,ending*rb])
    return side(0)-side(1)


def pack(worlds,beta,extras=True):
    nw=len(worlds);na=len(worlds[0]);d=3
    x=np.zeros((nw,na,d,len(beta)+(len(EXTRA) if extras else 0)),np.float32)
    z=np.zeros((nw,na,d),np.float32)
    terminal=np.full_like(z,-1.)
    for i,w in enumerate(worlds):
        assert len(w)==na
        for j,trace in enumerate(w):
            assert len(trace)==d
            for t,leaf in enumerate(trace):
                if isinstance(leaf,(int,float)):
                    assert leaf in (0,.5,1);terminal[i,j,t]=leaf
                else:
                    phi=ei.features(leaf)
                    x[i,j,t,:len(beta)]=phi
                    if extras:x[i,j,t,len(beta):]=tactical(leaf)
                    z[i,j,t]=np.clip(phi@beta,-25,25)
    return dict(x=x,z=z,terminal=terminal)


def path(r):return RUN/"boards"/f"{r['index']}.pkl.gz"


@torch.no_grad()
def collect(r):
    if path(r).exists():return
    board=data.load_gzip(parent.rootfile(r))["board"]
    act=parent.base.previous.reply.policy(r["seed"],ORIGINAL,r["own"],r["foe"],{})
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"]);m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for step in board["prefix"]:m.battle.step(step["choices"])
        assert m.battle.turn==r["turn"] and data.old.digest(m.obs())==r["digest"]
        out=dict(index=r["index"],digest=r["digest"],used=False)
        def observe(model,raw,view,s,prior,beta):
            engine=ei.engine();forecast=engine.forecast;extra={}
            def bundle(pos,orders,beliefs,depth):
                worlds=forecast(pos,orders,beliefs,depth)
                union=list(dict.fromkeys([*orders,*r["orders"]]))
                combined=forecast(pos,union,beliefs,depth)
                extra.update(union=union,combined=combined,native=len(worlds),ordinary=orders)
                if len(worlds)==len(combined)==8:
                    assert worlds==[[group[k] for k in range(len(orders))] for group in combined]
                return worlds
            with patch.object(engine,"forecast",bundle):
                res=data.ORIGINAL_PLANNER(model,raw,view,s,prior,beta)
            assert res["action"]==r["actions"][0] and res["ids"] is not None
            out.update(native=extra["native"],expanded=len(extra["combined"]))
            if out["native"]==out["expanded"]==8:
                ix=[extra["union"].index(cmd) for cmd in r["orders"]]
                worlds=[[w[k] for k in ix] for w in extra["combined"]]
                packet=pack(worlds,beta)
                frozen=np.where(packet["terminal"]>=0,packet["terminal"],1/(1+np.exp(-packet["z"]))).mean(0)
                expected=ei.backed_up_values(worlds,beta,depth=3)
                np.testing.assert_allclose(frozen,expected,atol=2e-7,rtol=0)
                pairs,lp=ei.distribution(model,raw)
                scores=lp.numpy()+ei.mechanics(view,pairs)@ei.fitted(s)
                assert np.array_equal(pairs[r["pool_ids"]].numpy(),r["actions"])
                gap=.025*(scores[r["pool_ids"]]-scores[res["ids"][0]])
                out.update(used=True,gap=gap,default_width=len(beta),**packet)
            return res
        with patch.object(league,"plan",observe):act(m,m.view,data.batch_obs(m.obs()))
        data.save_gzip(path(r),out)
    finally:m.battle.close()


def main(jobs):
    refs=[Path(__file__),OUT/"protocol.md",parent.OUT/"boards.json",parent.OUT/"inputs.json",parent.base.labels.games.OUT/"verified.json"]
    league.write_locked(OUT/"inputs.json",dict(hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    rows=data.read(parent.OUT/"boards.json");exp.pool(collect,[r for r in rows if not path(r).exists()],jobs);meta=[]
    for r in rows:
        b=data.load_gzip(path(r))
        meta.append(dict(index=r["index"],validation=r["validation"],seed=r["seed"],op=r["op"],used=b["used"],
                         native_worlds=b["native"],expanded_worlds=b["expanded"],sha256=league.v1.filehash(path(r))))
    league.write_locked(OUT/"features.json",meta)
    print("usable",sum(r["used"] for r in meta),"/",len(meta),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=20);a=p.parse_args();data.init();main(a.jobs)

