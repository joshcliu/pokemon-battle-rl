"""Evaluate decision-weighted forecasts on reciprocal full games and the frozen league."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train_mb_decision_weighted_replies as fit
from report_mb_belief_team_matrix import names

study,prev,data,league=fit.study,fit.prev,fit.data,fit.league
OUT,RUN,exp=study.OUT,study.RUN,study.exp
ARMS=(study.games.ARM,prev.ARM,study.PLACEBO,study.FOCUS)
NAMES=("Frozen six-order forecast","Uniform refit","Shuffled fourfold weights","Decision-changing turns weighted fourfold")


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(exp.games,"RUN",RUN),patch.object(exp.games,"policy",fit.policy):
        exp.games.game(task)


def play(arms,jobs):
    refs=[Path(__file__),Path(fit.__file__),OUT/"inputs.json"]
    if arms==ARMS[:2]: refs+=[prev.model_path(s) for s in data.SEEDS]
    else:refs+=[OUT/"fit-inputs.json",*[fit.path(a,s) for a in arms for s in data.SEEDS]]
    league.write_locked(OUT/("controls-lock.json" if arms==ARMS[:2] else "learners-lock.json"),
                        {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in matrix for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(8231364)
    exp.pool(game,[todo[i] for i in rng.permutation(len(todo))],jobs)


def select():
    matrix=data.read(OUT/"inputs.json")["matrix"]
    rows=[]
    for r in matrix:
        games=[data.read(path(r,a)) for a in ARMS]
        assert all(g[k]==games[0][k] for g in games[1:] for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],
                    scores=[g["score"] for g in games],digests=[g["digest"] for g in games]))
    rng=np.random.default_rng(72854621)
    avg=np.zeros(4);boot=np.zeros((24000,4));by_op={};by_seed={s:np.zeros(4) for s in data.SEEDS}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        pairs=[]
        for i in sorted({r["index"] for r in group}):
            left,right=sorted([r for r in group if r["index"]==i],key=lambda r:r["direction"])
            assert left["own"]==right["foe"] and left["foe"]==right["own"]
            pairs.append(np.mean([left["scores"],right["scores"]],0))
        x=np.array(pairs);by_op[op]=x.mean(0).tolist();avg+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        for s in data.SEEDS:by_seed[s]+=w*np.mean([r["scores"] for r in group if r["seed"]==s],0)
    np.testing.assert_allclose(avg,np.mean(list(by_seed.values()),0))
    comparisons={}
    for j,key in ((0,"vs_frozen"),(1,"vs_uniform"),(2,"vs_shuffled")):
        d=study.games.wide_eval.stats.contrast(boot,avg,3,j)
        d.update(improved=sum(r["scores"][3]>r["scores"][j] for r in rows),worsened=sum(r["scores"][3]<r["scores"][j] for r in rows))
        comparisons[key]=d
    promoted=study.FOCUS if avg[3]-max(avg[:2])>=.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=promoted,order=ARMS,scores=dict(zip(ARMS,avg.tolist(),strict=True)),
              paired=comparisons,by_opponent=by_op,by_seed={k:v.tolist() for k,v in by_seed.items()},fixtures=rows))
    print(dict(zip(ARMS,avg.tolist())),promoted,flush=True)


def version(arm,s):
    files=[OUT/"learners-lock.json",OUT/"selection.json",fit.path(arm,s)]
    dest=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def league_game(task):
    arm,t=task
    if arm=="parent":return study.inc.ev.play(task)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return fit.policy(s,arm,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    gate=exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",study.FOCUS),patch.object(gate,"version",version),patch.object(gate,"play",league_game):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    stages=("lock","smoke","collect","fit","controls","learners","select","screen")
    statuses={k:int((RUN/f"{k}.status").read_text()) for k in stages}
    assert not any(statuses.values())
    lab=data.read(OUT/"labels.json")
    f=[data.read(OUT/f"forecast-{seed}.json") for seed in data.SEEDS]
    assert all(x["uniform_weights_reproduced"] for x in f)
    def counts(held):
        group=[r for r in lab if r["validation"]==held]
        return sum(r["sensitive"] for r in group),sum(r["positions"] for r in group)
    fc,fn=counts(False);hc,hn=counts(True)
    md=["# Which observed opponent orders should receive more training weight?","",
        f"Revealing the opposing order changed the six-order planner’s chosen allied pair on {fc:,} of {fn:,} fitting decisions and {hc:,} of {hn:,} roster-disjoint validation decisions. Both variants of the marked positions used fourfold loss weight. The uniform controls reproduced every fitted parameter from the previous experiment.", "",
        "| Opponent predictor | Exact reply, all validation turns | Exact reply, sensitive turns | Sensitive-turn negative log likelihood ↓ | Weighted score on 256 full games |",
        "|---|---:|---:|---:|---:|"]
    for a,title in zip(ARMS,NAMES,strict=True):
        stat=lambda group,k:np.mean([x["metrics"][group][a][k] for x in f])
        md.append(f"| {title} | {stat('all','weighted_top1'):.2%} | {stat('sensitive','weighted_top1'):.2%} | {stat('sensitive','weighted_nll'):.3f} | {s['scores'][a]:.2%} |")
    for k,title in (("vs_uniform","uniform refit"),("vs_shuffled","shuffled weights"),("vs_frozen","63.94% league reference")):
        d=s["paired"][k];lo,hi=d["interval"]
        md+=["",f"Targeted weighting versus the {title} changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. The targeted player improved {d['improved']} outcomes and worsened {d['worsened']}."]
    if v["screen"]:
        a=v["screen"]
        comparison=study.inc.ev.evaluation.compare(study.inc.ev.evaluation.label(study.games.ARM),study.inc.ev.evaluation.label(study.FOCUS),"screen",list(data.SEEDS))
        league.write_locked(OUT/"against-six-order.json",comparison)
        lo,hi=comparison["paired_95_ci"]
        md+=["",f"The weighted model scored {a['weighted_score']:.2%} on 640 frozen league games, a change of {100*comparison['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] against the six-order reference."]
    else:md+=["","The targeted model did not clear the one-point promotion margin over both controls."]
    if v["confirmation"]:md+=["",f"The separate 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","Full-game intervals resample reciprocal roster pairs within opponent. Forecasting metrics average the four checkpoints on the same held positions. All policies share the battle actor, preview and simulation budget. The opponent’s submitted order was used only for offline labels.","",
        "[Protocol](protocol.md) · [Exact full-game teams and fours](team-matrix.md) · [Training and forecast-validation lineups](labels.json) · [Paired game scores](selection.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    rows=s["fixtures"];table=["# Exact full-game roster assignments","",
        "The four digits in each lineup identify the leads and reserves in submitted order, using the numbered species on each roster below.","",
        "| Seed | Opponent | Roster pair | Fours A / B when A plays | Fours B / A when B plays | Seat and simulator seed, A / B |",
        "|---:|---|---|---|---|---|"]
    for i in range(len(rows)//2):
        a,b=sorted([r for r in rows if r["index"]==i],key=lambda r:r["direction"])
        table.append(f"| {a['seed']} | {a['op']} | {Path(a['own']).stem} ↔ {Path(a['foe']).stem} | {a['lineup']} / {a['opp_lineup']} | {b['lineup']} / {b['opp_lineup']} | {a['seat']} {a['sim']} / {b['seat']} {b['sim']} |")
    table+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in rows for k in ("own","foe")}):
        table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n")
    league.write_locked(OUT/"audit.json",dict(statuses=statuses,seeds=list(data.SEEDS),fitting_labels=fn,validation_labels=hn,full_games=len(rows)*4))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("controls","learners","select","screen","report"));p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args();data.init()
    if args.stage in ("controls","learners"):play(ARMS[:2] if args.stage=="controls" else ARMS[2:],args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

