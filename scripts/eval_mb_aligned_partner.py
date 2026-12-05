"""Measure forecast alignment while keeping both proposed joint moves and opponents comparable."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train_mb_aligned_partner as fit

forecast,study,exp,data,league=fit.forecast,fit.study,fit.exp,fit.data,fit.league
OLD=forecast.ARM
ARMS=(OLD,fit.FROZEN,fit.ADD,fit.JOINT)
OUT,RUN=fit.OUT,fit.RUN


def policy(seed,arm,own,foe,audit):
    with patch.object(fit.train,"model",fit.model):
        actor=forecast.wide_eval.policy(seed,arm,own,foe,audit)
    def play(m,view,raw):
        with patch.object(data.context.ei,"public_beliefs",forecast.forecast.encodings):
            return actor(m,view,raw)
    return play


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(exp.games,"RUN",RUN),patch.object(exp.games,"policy",policy):
        exp.games.game(t)


def select(jobs):
    matrix=data.read(study.OUT/"inputs.json")["matrix"]
    refs=[Path(__file__),Path(fit.__file__),OUT/"branches.json",OUT/"fit-inputs.json",forecast.OUT/"selection.json",
           *[OUT/"models"/f"{a}-{s}.json" for a in (fit.ADD,fit.JOINT) for s in data.SEEDS],
           *[study.OUT/"models"/f"widepartnerjoint-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"game-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    pending=[(r,a) for r in matrix for a in ARMS[1:] if not path(r,a).exists()]
    rng=np.random.default_rng(258017)
    exp.pool(game,[pending[i] for i in rng.permutation(len(pending))],jobs)
    rows=[]
    for r in matrix:
        g=[data.read(forecast.path(r))]+[data.read(path(r,a)) for a in ARMS[1:]]
        assert all(z[k]==g[0][k] for z in g[1:] for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[z["score"] for z in g],audit=[z["audit"] for z in g]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    avg=np.zeros(4);boot=np.zeros((24000,4));by={}
    for op,w in weights.items():
        group=[r for r in rows if r["op"]==op]
        pairs=np.array([np.mean([r["scores"] for r in group if r["index"]==i],0) for i in sorted({r["index"] for r in group})])
        by[op]=pairs.mean(0).tolist();avg+=w*pairs.mean(0)
        boot+=w*pairs[rng.integers(len(pairs),size=(len(boot),len(pairs)))].mean(1)
    comparisons={}
    for i,j,label in [(i,0,ARMS[i]) for i in range(1,4)]+[(3,1,"alignment"),(3,2,"partner")]:
        d=forecast.wide_eval.stats.contrast(boot,avg,i,j)
        d.update(improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
        comparisons[label]=d
    best=int(avg[1:].argmax())+1
    league.write_locked(OUT/"selection.json",dict(selected=ARMS[best] if avg[best]-avg[0]>=.01-1e-12 else None,order=ARMS,
                     scores=dict(zip(ARMS,avg.tolist(),strict=True)),paired=comparisons,by_opponent=by,fixtures=rows))
    print(dict(zip(ARMS,avg.tolist(),strict=True)),flush=True)


def version(arm,s):
    refs=[OUT/"game-lock.json",OUT/"selection.json",forecast.OUT/"versions"/f"{OLD}-{s}.json"]
    refs.append(study.OUT/"models"/f"widepartnerjoint-{s}.json" if arm==fit.FROZEN else OUT/"models"/f"{arm}-{s}.json")
    name=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(name,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return name


def league_game(task):
    arm,t=task
    if arm=="parent":return study.inc.ev.play(task)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(s,arm,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(t)


def screen(jobs):
    gate=exp.games.gate
    arm=data.read(OUT/"selection.json")["selected"]
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",arm),patch.object(gate,"version",version),patch.object(gate,"play",league_game):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    b=data.read(OUT/"branches.json")
    features=data.read(OUT/"features.json")
    held=[r for r in features if r["held"]]
    assert len(held)==64 and len(features)-len(held)==512
    titles=("Six-order forecast alone","Partner head trained with alphabetical forecasts","Additive head trained with six-order forecasts","Partner head trained with six-order forecasts")
    md=["# Train the allied move policy with the opponent forecast used in play","",
        "The opponent network predicts both opposing orders. The allied policy scores legal combinations of our two commands. We froze the six-order opponent model, then fitted the allied head to terminal wins with either the original or the deployed forecast as input. All heads use the same 4,096 terminal outcomes. Every full game used the six-order forecast.", "",
        "| Allied decision policy | Weighted score in 128 full games | Change vs forecast alone, points [95%] | Branch gain on 64 boards |",
        "|---|---:|---:|---:|"]
    for i,(arm,title) in enumerate(zip(ARMS,titles,strict=True)):
        diff=branch="Reference"
        if i:
            d=s["paired"][arm];lo,hi=d["interval"];diff=f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            branch=f"{100*b['metrics'][arm]['mean']:+.2f} pp"
        md.append(f"| {title} | {s['scores'][arm]:.2%} | {diff} | {branch} |")
    for k,name in (("alignment","Training with the deployed forecasts"),("partner","Adding the partner interaction under the deployed forecast")):
        d=s["paired"][k];lo,hi=d["interval"];md+=["",f"{name} changed weighted full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    md+=["",f"The updated forecaster’s top command was among the four measured options on {sum(r['best_inside'] for r in held)}/64 held-out boards. Branch gains compare within the measured four. Full games use the ordinary eight-option shortlist."]
    if v["screen"]:
        scr=v["screen"]
        md+=["",f"The selected model {s['selected']} scored {scr['weighted_score']:.2%} on the 640-game league. The six-order forecast alone scored {data.read(forecast.OUT/'verified.json')['screen']['weighted_score']:.2%} on those games."]
    else:md+=["","No challenger cleared the one-point gain needed for a league evaluation."]
    if v["confirmation"]:md+=["",f"Independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Board parity and shortlist coverage](features.json) · [Full-game teams, lineups and results](selection.json) · [Six Pokémon on each roster](../sketch5-mb-wide-partner-credit/team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("select","screen","report"));p.add_argument("--jobs",type=int,default=30)
    a=p.parse_args();data.init()
    if a.stage=="select":select(a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:report()

