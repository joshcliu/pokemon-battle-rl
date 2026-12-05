"""Estimate separately selectable shortlist and final-move opportunities on independent draws."""
from itertools import combinations
from pathlib import Path

import numpy as np

import mb_staged_joint_credit as study

c,data,league,s,OUT=study.c,study.data,study.league,study.s,study.OUT
TITLES=("Search fallback","Change shortlist","Change final move","Change either or both")
CONTRASTS=((3,1),(3,2))


def assess():
    refs=[Path(__file__),OUT/"diagnostic-protocol.md",OUT/"inputs.json",OUT/"endings.json"]
    league.write_locked(OUT/"opportunity-lock.json",study.manifest(refs))
    rows=[]
    for r in data.read(c.OUT/"held-boards.json"):
        i=r["index"]
        point=np.zeros(4);counts=[1]*4;cross_both=0.
        if r["eligible"]:
            b=data.load_gzip(study.rootpath(i))
            draws=study.payoff(i)
            physical=[[tuple(a) for a in menu] for menu in b["actions"]]
            all_routes=[(j,k) for j in range(3) for k in range(4) if b["prior"][j,k]>0]
            supports=[[(0,0)],[(j,0) for j in range(3)],[(j,k) for j,k in all_routes if j==0],all_routes]
            menus=[]
            for support in supports:
                distinct={}
                for j,k in support:distinct.setdefault(physical[j][k],(j,k))
                menus.append(list(distinct.values()))
            counts=list(map(len,menus))
            for half in combinations(range(6),3):
                a=draws[list(half)].mean(0)
                other=sorted(set(range(6))-set(half))
                z=draws[other].mean(0)
                for h,menu in enumerate(menus):
                    j,k=max(menu,key=lambda pair:a[pair])
                    point[h]+=(z[j,k]-z[0,0])/20
                    if h==3:cross_both+=int(j!=0 and k!=0)/20
        rows.append(dict(index=i,op=r["op"],seed=r["seed"],gain=point.tolist(),counts=counts,cross_both=cross_both))
    weights=data.read(league.OUT/"weights.json")["weights"]
    def weighted(group):
        return sum(w*np.mean([r["gain"] for r in group if r["op"]==op],axis=0) for op,w in weights.items())
    estimate=weighted(rows)
    rng=np.random.default_rng(420931);boot=np.zeros((16000,4))
    for op,w in weights.items():
        g=np.array([r["gain"] for r in rows if r["op"]==op])
        boot+=w*g[rng.integers(len(g),size=(len(boot),len(g)))].mean(1)
    def effect(v,reps):
        return dict(delta=float(v),interval=np.quantile(reps,[.025,.975]).tolist())
    results=[effect(estimate[j],boot[:,j]) for j in range(4)]
    contrasts=[effect(estimate[a]-estimate[b],boot[:,a]-boot[:,b]) for a,b in CONTRASTS]
    seeds={str(k):weighted([r for r in rows if r["seed"]==k]).tolist() for k in data.SEEDS}
    league.write_locked(OUT/"opportunity.json",dict(rows=rows,estimates=results,contrasts=contrasts,seeds=seeds))
    def fmt(v):
        low,high=np.asarray(v["interval"])*100
        return f"{100*v['delta']:+.2f} [{low:+.2f}, {high:+.2f}]"
    md=["# Which decision offers recoverable terminal win score?","",
        "The diagnostic chooses a move using three native game endings from the same position, then scores it using the other three. All 20 splits contribute equally. Each position has three possible eight-command shortlists. Full-game promotion uses the separate deployed players.","",
        "| Available choices | Median distinct physical moves on eligible positions | Gain per scheduled game, points [95%] |","|---|---:|---:|"]
    eligible={r["index"] for r in data.read(c.OUT/"held-boards.json") if r["eligible"]}
    for j,title in enumerate(TITLES):
        median=np.median([r["counts"][j] for r in rows if r["index"] in eligible])
        md.append(f"| {title} | {median:g} | {fmt(results[j])} |")
    md+=["",f"Allowing both decisions gained {fmt(contrasts[0])} points over shortlist changes alone and {fmt(contrasts[1])} over final-move changes alone. These paired intervals resample complete positions within opponent.","","| Seed | Fallback | Shortlist | Final move | Both |","|---:|---:|---:|---:|---:|"]
    for k,g in seeds.items():md.append("| "+k+" | "+" | ".join(f"{100*v:+.2f}" for v in g)+" |")
    md+=["","[Registration](diagnostic-protocol.md) · [Per-position choices and gains](opportunity.json) · [Deployed policies and full games](README.md)"]
    (OUT/"opportunity.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    data.init();assess()

