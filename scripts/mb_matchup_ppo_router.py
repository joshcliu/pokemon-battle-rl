"""Collect complete paired episode rewards for one public opening-level planner decision."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_competitive_final_ppo as s
from mb_midgame_plan import matchup_hit
from poke_env.battle import Move

data,league=s.data,s.league
NAME="sketch5-mb-matchup-ppo-router"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
OLD,NEW=s.old.PARENT,s.PARENT
PPO,RIDGE="matchupbanditppo","matchupadvantageridge"
SUPPORT=frozenset(("tailwind","trickroom","followme","ragepowder","helpinghand","wideguard","fakeout","encore","spore","thunderwave","partingshot","taunt","willowisp"))
PROTECT=frozenset(("protect","detect","kingsshield","spikyshield","silktrap","burningbulwark","banefulbunker"))
SPREAD=frozenset(("alladjacent","alladjacentfoes"))


def attack_value(a,b):
    if not a or not b:
        return 0.
    return max((matchup_hit(a.species,k,b.species,b.ability or "") for k in a.moves),default=0.)


def group_features(team):
    if not team:return [0.]*9
    base=np.array([[m.base_stats[k] for k in ("hp","atk","def","spa","spd","spe")] for m in team],float)/120
    moves=[[m for m in x.moves.values()] for x in team]
    return [base[:,5].mean(),base[:,5].max(),base[:,5].min(),np.mean(np.maximum(base[:,1],base[:,3])),
            np.mean(base[:,0]*(base[:,2]+base[:,4])/2),np.mean(base[:,1]-base[:,3]),
            np.mean([any(m.id in SUPPORT for m in ms) for ms in moves]),np.mean([any(m.id in PROTECT for m in ms) for ms in moves]),
            np.mean([any(m.target and m.target.name.lower().replace("_","") in SPREAD for m in ms) for ms in moves])]


@torch.no_grad()
def features(seed,view,raw):
    own=[m for m in view.team.values() if m.selected_in_teampreview]
    enemy=list(view.opponent_team.values())
    a=[m for m in view.active_pokemon if m]
    b=[m for m in view.opponent_active_pokemon if m]
    assert len(own)==4 and len(enemy)==6
    bench=[m for m in own if m not in a]
    vec=[*group_features(own),*group_features(bench),*group_features(a),*group_features(enemy),*group_features(b)]
    for left,right in ((a,b),(b,a),(own,enemy),(enemy,own),(bench,b),(b,bench)):
        x=np.asarray([[attack_value(p,q) for q in right] for p in left])
        vec.extend([float(x.max()),float(x.max(1).mean()),float(x.max(0).min())] if x.size else [0.,0.,0.])
    pairs,trained=s.old.ppo.exact_scores(seed,raw,view,True)
    old_pairs,initial=s.old.ppo.exact_scores(seed,raw,view,False)
    assert torch.equal(pairs,old_pairs)
    ranked=[]
    for z in (initial,trained):
        q=np.exp(z-z.max())
        q/=q.sum()
        order=np.argsort(-q,kind="stable")
        ranked.append(order)
        best=pairs[order[0]].tolist()
        vec.extend([float(q.max()),float(q[order[:8]].sum()),float(-(q*np.log(np.maximum(q,1e-20))).sum()),
                 float(sum(1<=j<=6 for j in best)),float(all(j>=7 for j in best) and (best[0]-7)%5==(best[1]-7)%5)])
    vec.extend([np.log1p(len(pairs))/5.,float(ranked[0][0]==ranked[1][0]),len(set(ranked[0][:8])&set(ranked[1][:8]))/8,
                float(np.std(trained-initial)),float(view.turn==1)])
    x=np.asarray(vec,dtype=np.float32)
    assert len(x)==78 and np.isfinite(x).all()
    return x


def lock():
    inp=data.read(s.OUT/"inputs.json")
    teams=inp["training_teams"]
    used={tuple(sorted((r["own"],r["foe"]))) for r in [*inp["cases"],*inp["matrix"],*data.fixture_bank()]}
    rng=np.random.default_rng(31598042)
    fixtures=[]
    def add(op,seeds):
        while True:
            a,b=rng.choice(teams,2,replace=False).tolist()
            pair=tuple(sorted((a,b)))
            if pair not in used:
                used.add(pair)
                break
        i=len(fixtures)//2
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            fixtures.append(dict(index=i,direction=j,seed=seeds[j],op=op,own=own,foe=foe,seat=("p1","p2")[(i+j)%2],sim=1643810000+51*i+j))
    for seed in data.SEEDS:
        for k,op in enumerate(league.OPPONENTS):
            for _ in range(9 if k<3 else 26):
                add(op,(seed,seed))
    for op in s.CHAMPIONS:
        add(op,(2,3))
        add(op,(4,5))
    for seed in data.SEEDS:
        assert [sum(r["op"]==op and r["seed"]==seed for r in fixtures) for op in league.OPPONENTS]==[18,18,18,53,53]
    refs=[Path(__file__),OUT/"protocol.md",s.OUT/"inputs.json",s.old.OUT/"verified.json",league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json",dict(training=fixtures,matrix=inp["matrix"],hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def path(r,arm,split):
    return RUN/split/arm/f"{r['index']}-{r['direction']}.json"


def collect(job):
    r,arm,split=job
    if path(r,arm,split).exists():return
    def capture(seed,label,own,foe,audit):
        ref=s.original.policy(seed,label,own,foe,audit)
        def play(m,v,raw):
            if "context" not in audit:audit["context"]=features(seed,v,raw).tolist()
            return ref(m,v,raw)
        return play
    runner=s.old.exp.games
    with patch.object(runner,"policy",capture),patch.object(runner,"path",lambda r,a:path(r,a,split)):
        runner.game((r,arm))


def games(split,jobs):
    inp=data.read(OUT/"inputs.json")
    arms=(OLD,NEW) if split=="training" else (OLD,)
    tasks=[(r,a,split) for r in inp["training" if split=="training" else "matrix"] for a in arms if not path(r,a,split).exists()]
    order=np.random.default_rng(881234).permutation(len(tasks))
    s.old.exp.pool(collect,[tasks[i] for i in order],jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","training","selection"))
    p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    else:games(a.stage,a.jobs)

