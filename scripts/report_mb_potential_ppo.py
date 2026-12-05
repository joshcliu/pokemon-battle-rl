"""Check every fixture and report crossed-roster intervals and seed-specific scores."""
import argparse
import csv
import gzip
import json
from itertools import combinations

import numpy as np
from mb_potential import ARMS, OUT, RUN, STEPS, json_file
from mb_policy_iteration_eval import SEEDS
from eval_mb_potential_ppo import cells

PAIRS=tuple(combinations(ARMS,2))


def describe(x):
    rng=np.random.default_rng(20261203)
    ia=rng.integers(8,size=(20000,8,1))
    ib=rng.integers(8,size=(20000,1,8))
    means=x.mean(axis=(2,3,4))
    draws=100*means[ia,ib].mean(axis=(1,2))
    return dict(percent=round(100*x.mean(),3),
                ci95=np.round(np.percentile(draws,[2.5,97.5]),3).tolist(),
                ci97_5=np.round(np.percentile(draws,[1.25,98.75]),3).tolist(),
                seed_percent=np.round(100*x.mean(axis=(0,1,3,4)),3).tolist())


def read_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def report(steps):
    bc=np.full((3,8,8,4,2,4),np.nan)
    direct=np.full((3,8,8,4,2,2),np.nan)
    rows=[]
    for seed,i,j,a,b in cells():
        g=read_csv(RUN/"scores"/str(steps)/f"{seed}-{i}-{j}.csv")
        assert len(g)==36
        fixtures={}
        for r in g:
            rewards=int(r["reward"])
            assert rewards in (-1,0,1)
            assert [int(r[f]) for f in ("steps","seed","i","j")]==[steps,seed,i,j]
            d,rep,sim=[int(r[f]) for f in ("direction","rep","sim")]
            arm,other=r["arm"],r["opponent"]
            assert r["side"]==("p1","p2")[rep%2]
            if r["mode"]=="bc":
                assert other=="bc" and d in (0,1) and 0<=rep<4
                assert sim==1_100_000_000+seed*100000+i*1000+j*20+d*6+rep
                expected=(a,b) if d==0 else (b,a)
                ix=ARMS.index(arm),i,j,SEEDS.index(seed),d,rep
                assert np.isnan(bc[ix])
                bc[ix]=rewards==1
            else:
                assert r["mode"]=="direct" and d in (0,1) and rep in (0,1)
                assert sim==1_120_000_000+seed*100000+i*1000+j*20+rep
                expected=(a,b)
                pair=(arm,other) if d==0 else (other,arm)
                ix=PAIRS.index(pair),i,j,SEEDS.index(seed),d,rep
                assert np.isnan(direct[ix])
                direct[ix]=rewards if d==0 else -rewards
            assert [r["own"],r["foe"]]==[p.rsplit("/",1)[-1][:-4] for p in expected]
            key=r["mode"],sim
            lineup=(r["lineup"],r["opp_lineup"])
            assert fixtures.setdefault(key,lineup)==lineup
        rows.extend(g)
    assert np.isfinite(bc).all() and np.isfinite(direct).all()
    outfile=OUT/f"games-{steps}.csv.gz"
    with gzip.open(outfile.with_suffix(".tmp"),"wt") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    outfile.with_suffix(".tmp").replace(outfile)
    result={"steps":steps,"bc":{},"paired_pp":{},"head_to_head":{}}
    for i,arm in enumerate(ARMS):
        result["bc"][arm]=dict(games=bc[i].size,wins=int(bc[i].sum()),**describe(bc[i]))
    for ix,(a,b) in enumerate(PAIRS):
        # Contrast newer intervention minus preceding arm.
        delta=bc[ARMS.index(b)]-bc[ARMS.index(a)]
        result["paired_pp"][f"{b}-{a}"]=describe(delta)
        rew=-direct[ix]
        result["head_to_head"][f"{b}-{a}"]=dict(wins=int((rew==1).sum()),losses=int((rew==-1).sum()),
                                               ties=int((rew==0).sum()),**describe((rew+1)/2))
    hs={}
    for seed in SEEDS:
        t=[read_csv(OUT/"training"/f"{arm}-{seed}.csv") for arm in ARMS]
        sha={r[0]["first_rollout_sha"] for r in t}
        assert len(sha)==1 and len(next(iter(sha)))==64
        assert all(any(int(r["steps"])==steps for r in t0) for t0 in t)
        hs[seed]=dict(first_rollout_sha=next(iter(sha)),critic_coefficient=float(next(
            r for r in t[2] if int(r["steps"])==steps)["phi_coef"]))
    result["training_checks"]=hs
    json_file(OUT/f"summary-{steps}.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("steps",type=int,choices=STEPS)
    report(p.parse_args().steps)
