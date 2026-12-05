"""Replicate the frozen shared PPO actor on one larger independent full-game panel."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_actor_first_joint_ppo as control
import eval_mb_onpolicy_final_critic as first
from report_mb_belief_team_matrix import names

p,s,data,league=first.study,first.s,first.data,first.league
NAME="sketch5-mb-joint-actor-replication"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,ACTOR=p.BASE,p.ARMS[1]
ARMS=(BASE,ACTOR)


def lock():
    src=data.read(s.OUT/"inputs.json")
    pool=src["validation_teams"]
    previous=data.read(first.OUT/"inputs.json")["matrix"]
    others=data.read(control.OUT/"inputs.json")["matrix"]
    sealed=data.read(league.v1.OUT/"rosters.json");dev=data.read(league.v1.OUT/"development.json")
    protected={league.v1.filehash(data.ROOT/t) for t in src["training_teams"]+dev["a"]+dev["b"]+sealed["test_a"]+sealed["test_b"]}
    assert all(league.v1.filehash(data.ROOT/t) not in protected for t in pool)
    used={tuple(sorted((r["own"],r["foe"]))) for g in (previous,others,src["matrix"],src["cases"],data.fixture_bank(),
            s.old.matrix(),s.old.base.matrix(),s.prior.fresh_matrix(),data.read(s.prior.risk.OUT/"inputs.json")["matrix"]) for r in g}
    rng=np.random.default_rng(57249521)
    out=[]
    for i in range(128):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist()
            key=tuple(sorted((a,b)))
            if key not in used:break
        else:raise ValueError("insufficient unused pairings")
        used.add(key)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            t=previous[(i%64)*2+j]
            out.append(dict(t,index=i,direction=j,own=own,foe=foe,sim=1748190000+37*i+j))
    refs=[OUT/"protocol.md",Path(__file__),control.OUT/"selection.json",first.OUT/"selection.json",
          *[p.ckpt(seed,ACTOR,3) for seed in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(matrix=out,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def path(r,a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    runner=s.old.exp.games
    def policy(seed,a,own,foe,audit):return p.policy(seed,a,3,own,foe,audit)
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(t)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    tasks=[(r,a) for r in rows for a in ARMS if not path(r,a).exists()]
    order=np.random.default_rng(104584).permutation(len(tasks))
    s.old.exp.pool(game,[tasks[i] for i in order],jobs)


def effects(sets,seed):
    pt=np.zeros(2)
    boot=np.zeros((24000,2))
    rng=np.random.default_rng(seed)
    n=sum(len(g) for g in sets)
    for games in sets:
        for op,w in data.read(league.OUT/"weights.json")["weights"].items():
            grp=[g for g in games if g["op"]==op]
            vals=[]
            for i in sorted({g["index"] for g in grp}):
                a,b=sorted((g for g in grp if g["index"]==i),key=lambda t:t["direction"])
                assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
                vals.append(np.mean([a["scores"],b["scores"]],axis=0))
            x=np.array(vals);weight=w*len(games)/n
            pt+=weight*x.mean(0)
            boot+=weight*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    return dict(games=n,baseline=pt[0],actor=pt[1],delta=pt[1]-pt[0],interval=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist())


def select():
    sets=[]
    keys=set()
    for folder,i in ((first.OUT,2),(control.OUT,1)):
        prev=data.read(folder/"selection.json")
        rows=[dict(r,scores=[r["scores"][0],r["scores"][i]]) for r in prev["fixtures"]]
        sets.append(rows)
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g],digests=[x["digest"] for x in g]))
    sets.append(rows)
    for batch in sets:
        group={tuple(sorted((r["own"],r["foe"]))) for r in batch}
        assert len(group)*2==len(batch) and group.isdisjoint(keys)
        keys.update(group)
    panels={k:effects([batch],810832+j) for j,(k,batch) in enumerate(zip(("original","gradient_control","replication"),sets,strict=True))}
    panels["pooled"]=effects(sets,810999)
    fresh=panels["replication"]
    selected=ACTOR if fresh["delta"]>=.01-1e-12 else None
    for label,folder in (("original",first.OUT),("gradient_control",control.OUT)):
        expected=data.read(folder/"selection.json")["scores"]
        np.testing.assert_allclose([panels[label]["baseline"],panels[label]["actor"]],[expected[a] for a in ARMS],atol=1e-10,rtol=0)
    league.write_locked(OUT/"selection.json",dict(selected=selected,scores={BASE:fresh["baseline"],ACTOR:fresh["actor"]},panels=panels,fixtures=rows))
    print(panels,selected,flush=True)


def version(arm,seed):
    files=[OUT/"inputs.json",OUT/"selection.json",p.ckpt(seed,arm,3)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def screen(jobs):
    with patch.object(first,"OUT",OUT),patch.object(first,"version",version):
        first.screen(jobs)


def report():
    steps={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","games","select","screen")}
    assert not any(steps.values())
    sel=data.read(OUT/"selection.json")
    v=data.read(OUT/"verified.json")
    md=["# One independent replication of the frozen joint PPO actor","",
        "The same four checkpoint files played in every panel. The third panel was specified after the first two had opposite signs. It used 128 previously unused reciprocal pairings and determined promotion. The pooled comparison includes all three panels, with weights proportional to the number of games.","",
        "| Full-game panel | Games per policy | Fixed slot-averaged player | Joint PPO | Paired change, points [95%] |","|---|---:|---:|---:|---:|"]
    for label,title in (("original","Original comparison"),("gradient_control","Control in gradient experiment"),("replication","Independent replication"),("pooled","All panels")):
        k=sel["panels"][label];lo,hi=k["interval"]
        md.append(f"| {title} | {k['games']} | {k['baseline']:.2%} | {k['actor']:.2%} | {100*k['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    if v["screen"]:
        dif=data.read(OUT/"against-slot-average.json");lo,hi=dif["paired_95_ci"]
        md+=["",f"The frozen league score was {v['screen']['weighted_score']:.2%} on 640 games. The paired difference from the 66.79% baseline was {100*dif['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:md+=["","The third panel did not meet the one-point threshold for an official league evaluation."]
    if v["confirmation"]:md+=["",f"The separate 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Prespecified replication](protocol.md) · [Exact team matrix and native fours](team-matrix.md) · [Full games and panel estimates](selection.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    matrix=["# Independent replication matchups","","Each row gives the native fours. The first two digits are the leads, using the six-Pokémon order below.","","| Seed | Opponent | Our team | Opposing team | Our four | Their four | Seat | Battle RNG |","|---:|---|---|---|---|---|---|---:|"]
    for r in sel["fixtures"]:
        matrix.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    matrix+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(matrix)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=steps,replication_games=256,pooled_games=512))
    print("\n".join(md[:13]),flush=True)


if __name__=="__main__":
    g=argparse.ArgumentParser()
    g.add_argument("stage",choices=("lock","games","select","screen","report"))
    g.add_argument("--jobs",type=int,default=48)
    a=g.parse_args()
    data.init()
    if a.stage=="lock":lock()
    elif a.stage=="games":games(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

