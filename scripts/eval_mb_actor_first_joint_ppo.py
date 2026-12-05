"""Compare the ordinary and two controlled gradient updates on fresh native full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_actor_first_joint_ppo as study
import eval_mb_competitive_final_ppo as panel
from report_mb_belief_team_matrix import names

s,parent,data,league=study.s,study.parent,study.data,study.league
ARMS,OUT,RUN=study.ARMS,study.OUT,study.RUN


def path(r,a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:return parent.policy(seed,arm,3,own,foe,audit)
    with patch.object(parent,"frozen",lambda *args:study.learned(seed,arm)):
        return parent.policy(seed,study.JOINT,3,own,foe,audit)


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(job)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    files=[Path(__file__),Path(study.__file__),OUT/"inputs.json",
           *[OUT/"updates"/f"{a}-{k}.json" for a in ARMS[1:] for k in data.SEEDS]]
    league.write_locked(OUT/"game-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    tasks=[(r,a) for r in rows for a in ARMS if not path(r,a).exists()]
    perm=np.random.default_rng(293222).permutation(len(tasks))
    s.old.exp.pool(game,[tasks[i] for i in perm],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(v[k]==g[0][k] for v in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[v["score"] for v in g],
                     digests=[v["digest"] for v in g],audit=[v["audit"] for v in g]))
    pt=np.zeros(4)
    boot=np.zeros((24000,4))
    rng=np.random.default_rng(714296)
    by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        grp=[r for r in rows if r["op"]==op]
        result=[]
        for i in sorted({r["index"] for r in grp}):
            a,b=sorted((r for r in grp if r["index"]==i),key=lambda x:x["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            result.append(np.mean((a["scores"],b["scores"]),axis=0))
        x=np.array(result)
        by[op]=x.mean(0).tolist()
        pt+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    contrasts={}
    for i in range(1,4):
        for j in range(i):
            contrasts[ARMS[i]+"/"+ARMS[j]]=dict(delta=pt[i]-pt[j],interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist(),
                improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    ix=int(np.argmax(pt[2:]))+2
    chosen=ARMS[ix] if pt[ix]>=pt[:2].max()+.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=chosen,scores=dict(zip(ARMS,pt.tolist(),strict=True)),paired=contrasts,
                by_opponent=by,fixtures=rows))
    print(pt,chosen,flush=True)


def version(arm,seed):
    fs=[OUT/"game-lock.json",OUT/"selection.json",study.ckpt(seed,arm)]
    lock=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(lock,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in fs})
    return lock


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):panel.screen(jobs)
    a=data.read(OUT/"selection.json")["selected"]
    if a:
        e=panel.league_eval
        league.write_locked(OUT/"against-slot-average.json",e.compare(e.label(study.BASE),e.label(a),"screen",list(data.SEEDS)))


def report():
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","fit","games","select","screen")}
    assert not any(states.values())
    r=data.read(OUT/"selection.json")
    v=data.read(OUT/"verified.json")
    datafit={a:[data.read(OUT/"updates"/f"{a}-{seed}.json") for seed in data.SEEDS] for a in ARMS[1:]}
    err=max(x["control_max_error"] for x in datafit[study.JOINT])
    md=["# Controlling the critic update in joint PPO","",
        f"All four ordinary third-update checkpoints were reproduced from the original 256 on-policy games. The largest absolute parameter difference was {err:.3g}. Both interventions reused the same decisions, sampled actions, advantages, terminal returns and minibatches. Each policy then played 128 fresh full games.","",
        "| PPO policy | Weighted score | Difference from ordinary PPO, points [paired 95%] | Shortened critic gradient / minibatches | Projected / minibatches |",
        "|---|---:|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Fixed slot-averaged policy","Ordinary shared actor–critic","Cap critic norm at actor norm","Cap and remove opposing critic component"),strict=True)):
        d=shortened=projected="—"
        if i>=2:
            dif=r["paired"][a+"/"+study.JOINT];lo,hi=dif["interval"]
            d=f"{100*dif['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            counts=[t["counts"] for t in datafit[a]]
            total=sum(t["steps"] for t in counts)
            shortened=f"{sum(t['clipped'] for t in counts)} / {total}"
            projected=f"{sum(t['projected'] for t in counts)} / {total}"
        md.append(f"| {title} | {r['scores'][a]:.2%} | {d} | {shortened} | {projected} |")
    d=r["paired"][study.PROJECT+"/"+study.CAP];lo,hi=d["interval"]
    md+=["",f"Adding projection after controlling the value-gradient norm changed score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    if v["screen"]:
        diff=data.read(OUT/"against-slot-average.json");lo,hi=diff["paired_95_ci"]
        md+=["",f"The promoted model scored {v['screen']['weighted_score']:.2%} on the 640-game league. Its paired change from the 66.79% player was {100*diff['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:md+=["","Neither changed update exceeded both fixed controls by the prespecified one point."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol and literature](protocol.md) · [Source gradient measurements](../sketch5-mb-onpolicy-final-critic/gradient-audit.md) · [All four choices, teams, native fours and outcomes](selection.json) · [Team matrix](team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    table=["# Team matrix for the gradient comparison","","All four policies played both directions. In each four the first two roster slots are the leads.","","| Seed | Opponent | Our team | Opposing team | Our four | Their four | Seat | Battle seed |","|---:|---|---|---|---|---|---|---:|"]
    for g in r["fixtures"]:
        table.append(f"| {g['seed']} | {g['op']} | {Path(g['own']).stem} | {Path(g['foe']).stem} | {g['lineup']} | {g['opp_lineup']} | {g['seat']} | {g['sim']} |")
    table+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({g[k] for g in r["fixtures"] for k in ("own","foe")}):
        table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=states,control_max_error=err,fitting_games=256,selection_games_per_arm=128))
    print("\n".join(md[:12]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=40)
    args=p.parse_args()
    data.init()
    if args.stage=="games":games(args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

