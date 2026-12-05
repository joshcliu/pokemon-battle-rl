"""Evaluate the risk rule on fresh reciprocal games only after its independent-draw gate."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_ppo_alternative_moves as initial
import mb_world_risk_ppo as fit
from report_mb_belief_team_matrix import names

study,data,league,ei=fit.study,fit.data,fit.league,fit.leaf.ei
OUT,RUN=fit.OUT,fit.RUN
ARMS=(study.PARENT,study.FREE,fit.ARM)
BACKUP=ei.backed_up_values


@functools.lru_cache(maxsize=4)
def params(s):return data.read(OUT/"models.json")[str(s)]


def policy(s,arm,own,foe,audit):
    if arm!=fit.ARM:return initial.policy(s,arm,own,foe,audit)
    m=params(s);ref=initial.policy(s,study.FREE,own,foe,audit)
    def act(match,view,raw):
        def backed(worlds,beta,depth):
            q=np.stack([BACKUP([w],beta,depth) for w in worlds])
            z=q@fit.DEPTH;features=fit.summarize_worlds(z,z[:,0].mean())
            baseline=q.mean(0);delta=fit.value(features,m["low"],m["high"])-features[0]
            assert np.isclose(fit.DEPTH.sum(),1.)
            audit["risk_changed"]=audit.get("risk_changed",0)+int(features[0].argmax()!=(features[0]+delta).argmax())
            return baseline+delta[:,None]
        with patch.object(ei,"backed_up_values",backed):return ref(match,view,raw)
    return act


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(study.exp.games,"RUN",RUN),patch.object(study.exp.games,"policy",policy):study.exp.games.game(t)


def select(jobs):
    passes=data.read(OUT/"branches.json")["passed"]
    if not passes:
        league.write_locked(OUT/"selection.json",dict(selected=None,played=False));return
    files=[Path(__file__),OUT/"inputs.json",OUT/"branches.json",OUT/"models.json"]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    matrix=data.read(OUT/"inputs.json")["matrix"];todo=[(r,a) for r in matrix for a in ARMS if not path(r,a).exists()]
    idx=np.random.default_rng(698315).permutation(len(todo));study.exp.pool(game,[todo[i] for i in idx],jobs)
    rows=[]
    for r in matrix:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g],audit=[x["audit"] for x in g]))
    mean=np.zeros(3);boot=np.zeros((24000,3));rng=np.random.default_rng(398531);by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op];pairs=[]
        for i in sorted(set(r["index"] for r in group)):
            a,b=sorted([r for r in group if r["index"]==i],key=lambda r:r["direction"])
            assert a["own"]==b["foe"] and a["foe"]==b["own"]
            pairs.append(np.mean([a["scores"],b["scores"]],0))
        x=np.array(pairs);by[op]=x.mean(0).tolist();mean+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    paired={ARMS[i]:dict(delta=mean[2]-mean[i],interval=np.quantile(boot[:,2]-boot[:,i],[.025,.975]).tolist()) for i in (0,1)}
    passed=mean[2]>=max(mean[:2])+.01-1e-12
    league.write_locked(OUT/"selection.json",dict(played=True,selected=fit.ARM if passed else None,paired=paired,by_opponent=by,
                      scores=dict(zip(ARMS,mean.tolist(),strict=True)),fixtures=rows))


def version(arm,s):
    files=[OUT/"game-lock.json",OUT/"selection.json",OUT/"models.json"];p=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files});return p


def bench(job):
    a,t=job
    if a=="parent":return study.base.labels.inc.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(s,a,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    gate=study.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",fit.ARM),patch.object(gate,"version",version),patch.object(gate,"play",bench):gate.screen(jobs)


def report():
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("anchors","fit","select","screen")};assert not any(states.values())
    b=data.read(OUT/"branches.json");s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    md=["# Should search account for uncertainty across public worlds?","",
        "The learner can emphasize the lower tail of simulated win values when its first proposal is ahead, and the upper tail when behind. The mean-value baseline and learner use the same PPO proposals. Opponent identity and terminal outcomes are absent from the decision inputs.","",
        "| Terminal comparison | Boards | Change from mean-value search, points [95%] | Choices changed |","|---|---:|---:|---:|"]
    for key,title in (("unused_fitting","Two unused draws on fitting boards"),("held","All six draws on separate held boards")):
        z=b[key];lo,hi=z["interval"];md.append(f"| {title} | {z['boards']} | {100*z['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {z['changed']:.2%} |")
    if s["played"]:
        md+=["","| Player | Weighted score on 128 complete games |","|---|---:|"]
        for a,title in zip(ARMS,("Frozen six-order policy","Outside PPO proposals ranked by mean","Outside PPO proposals with learned tail weights"),strict=True):
            md.append(f"| {title} | {s['scores'][a]:.2%} |")
        for a in ARMS[:2]:
            z=s["paired"][a];lo,hi=z["interval"];md+=["",f"Against {a}, the paired change was {100*z['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
        table=["# Exact full-game teams and lineups","","Two leads precede two reserves in the four roster positions.","","| Seed | Opponent | A ↔ B | Fours A/B with A playing | Fours B/A with B playing | Simulator seeds and seats |","|---:|---|---|---|---|---|"]
        rr=s["fixtures"]
        for i in range(len(rr)//2):
            a,c=sorted([r for r in rr if r["index"]==i],key=lambda r:r["direction"])
            table.append(f"| {a['seed']} | {a['op']} | {Path(a['own']).stem} ↔ {Path(a['foe']).stem} | {a['lineup']} / {a['opp_lineup']} | {c['lineup']} / {c['opp_lineup']} | {a['seat']} {a['sim']} / {c['seat']} {c['sim']} |")
        table+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
        for t in sorted({r[k] for r in rr for k in ("own","foe")}):table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
        (OUT/"team-matrix.md").write_text("\n".join(table)+"\n")
        md+=["","[Exact full-game teams and lineups](team-matrix.md)"]
    else:md+=["","The independent branch gate was missed, so the full-game comparison was skipped."]
    if v["screen"]:md+=["",f"The 640-game league score was {v['screen']['weighted_score']:.2%}."]
    if v["confirmation"]:md+=["",f"Independent confirmation over 1,280 games scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Fitted tail weights](models.json) · [Branch results](branches.json) · [Full-game decision](selection.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");league.write_locked(OUT/"audit.json",states)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("select","screen","report"));p.add_argument("--jobs",type=int,default=32);a=p.parse_args();data.init()
    if a.stage=="select":select(a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:report()

