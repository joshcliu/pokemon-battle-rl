"""Compare three matched terminal-credit heads on the independently fixed full games."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_belief_action_ppo as paired
import train_mb_forecast_joint_credit as train

s = train.study
exp, data, league = s.exp, s.data, s.league
ARMS = ("incumbent", *s.ARMS)
TITLES = ("Incumbent", "Joint move features", "Joint moves with neural forecast", "Joint moves with incumbent forecast")


@functools.lru_cache(maxsize=12)
def model(seed,arm):
    return data.read(s.OUT/"models"/f"{arm}-{seed}.json")


def policy(seed, arm, own, foe, audit):
    def choose(res,pairs,orders,X):
        if X is None or arm=="identity":
            return res
        score=s.score(res)
        base=(score-score.max())/exp.TEMP
        k=int(train.logits(base,X[arm],model(seed,arm)).argmax())
        return dict(res,action=pairs[k])
    return s.policy(seed,own,foe,choose)


def local_game(r,a):
    return s.RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(exp.games,"RUN",s.RUN),patch.object(exp.games,"policy",policy):
        exp.games.game(task)


def parity(jobs):
    old=data.read(exp.OUT/"parity.json")["fixtures"]
    rows=[{k:v for k,v in r.items() if k not in ("digest","reward","lineup","opp_lineup")} for r in old]
    exp.pool(game,[(r,"identity") for r in rows],min(10,jobs))
    for r in old:
        g=data.read(local_game(r,"identity"))
        assert g["digest"]==r["digest"] and (1+r["reward"])/2==g["score"]
        assert all(g[k]==r[k] for k in ("lineup","opp_lineup","seed","sim"))
    league.write_locked(s.OUT/"parity.json",dict(games=len(rows),fixtures=old))


def play_validation(jobs):
    refs=[s.OUT/"inputs.json",s.OUT/"parity.json",Path(__file__),*[s.OUT/"models"/f"{a}-{i}.json" for a in s.ARMS for i in data.SEEDS]]
    league.write_locked(s.OUT/"checkpoints.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    matrix=data.read(s.OUT/"inputs.json")["matrix"];rng=np.random.default_rng(7270011)
    tasks=[(r,a) for r in matrix for a in s.ARMS if not local_game(r,a).exists()]
    exp.pool(game,[tasks[k] for k in rng.permutation(len(tasks))],jobs)


def select():
    matrix=data.read(s.OUT/"inputs.json")["matrix"]
    source=data.read(exp.OUT/"selection.json")["fixtures"]
    refs={(r["index"],r["direction"]):r for r in source}
    rows=[]
    for r in matrix:
        ref=refs[r["index"],r["direction"]]
        games=[data.read(paired.path(r,"incumbent")),*[data.read(local_game(r,a)) for a in s.ARMS]]
        assert ref["digests"][0]==games[0]["digest"] and ref["scores"][0]==games[0]["score"]
        assert all(all(g[k]==ref[k] for k in (*r,"lineup","opp_lineup")) for g in games)
        rows.append(dict(**r,lineup=ref["lineup"],opp_lineup=ref["opp_lineup"],
                         scores=[g["score"] for g in games],digests=[g["digest"] for g in games]))
    avg=np.zeros(len(ARMS));boot=np.zeros((24000,len(ARMS)));by_op={};by_seed={k:np.zeros(len(ARMS)) for k in data.SEEDS}
    rng=np.random.default_rng(77291111)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        items=[r for r in rows if r["op"]==op];indices=sorted({r["index"] for r in items})
        pairs=np.array([np.mean([r["scores"] for r in items if r["index"]==k],0) for k in indices])
        by_op[op]=pairs.mean(0).tolist();avg+=w*pairs.mean(0)
        boot+=w*pairs[rng.integers(len(indices),size=(len(boot),len(indices)))].mean(1)
        for k in data.SEEDS:
            by_seed[k]+=w*np.mean([r["scores"] for r in items if r["seed"]==k],0)
    np.testing.assert_allclose(np.mean(list(by_seed.values()),0),avg)
    comp={a:paired.contrast(boot,avg,i,0) for i,a in enumerate(ARMS) if i}
    for i,j in ((2,1),(3,1),(3,2)):
        comp[ARMS[i]+"_minus_"+ARMS[j]]=paired.contrast(boot,avg,i,j)
    best=1+int(avg[1:].argmax());selected=ARMS[best] if avg[best]-avg[0]>=.01 else None
    league.write_locked(s.OUT/"selection.json",dict(order=ARMS,selected=selected,paired=comp,by_opponent=by_op,
                    by_seed={k:v.tolist() for k,v in by_seed.items()},scores=dict(zip(ARMS,avg.tolist())),fixtures=rows))


def version(arm,seed):
    refs=[s.OUT/"checkpoints.json",s.OUT/"selection.json",s.OUT/"models"/f"{arm}-{seed}.json"]
    path=s.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(path,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return path


def league_game(t):
    arm,task=t
    if arm=="parent":
        return s.inc.ev.play(t)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":
            return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def report():
    statuses={k:int((s.RUN/f"{k}.status").read_text()) for k in ("lock","roots","fit","validation","parity","games","select","screen")}
    assert not any(statuses.values())
    b=data.read(s.OUT/"branches.json");measured=data.read(s.OUT/"selection.json");screen=data.read(s.OUT/"verified.json")
    lines=["# Train the allied move pair against a forecast of incoming attacks", "",
        "The same 155 fitting positions supplied eight matched terminal outcomes for each of four legal allied commands. A clipped, full-information policy update optimized a bounded linear correction to their search scores. The three variants use identical terminal outcomes and move-pair features. Their tactical inputs use a masked forecast, the direct neural forecast, or the incumbent’s public legal reply distribution. All three keep the same eight search candidates, eight worlds and three turns.", "",
        "| Joint policy | Weighted win rate, 128 full games | Change from incumbent in points [paired 95%] | Greedy gain on 64 held-out positions |",
        "|---|---:|---:|---:|"]
    for arm,title in zip(ARMS,TITLES,strict=True):
        d=measured["paired"].get(arm)
        effect="Reference" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        branch="Reference" if d is None else f"{100*b['metrics'][arm]['greedy']['mean']:+.2f} pp"
        lines.append(f"| {title} | {measured['scores'][arm]:.2%} | {effect} | {branch} |")
    lines+=["","Full-game intervals resample reciprocal pairs within opponent. The branch diagnostic uses the two champion opponents and incumbent continuations. It tests a single decision per saved position."]
    if screen["screen"]:
        lines+=["",f"The promoted head scored {screen['screen']['weighted_score']:.2%} on 640 development games."]
    else:
        lines+=["","No head reached the one-point promotion margin on matched full games."]
    if screen["confirmation"]:
        lines+=["",f"The independent 1,280-game confirmation scored {screen['confirmation']['weighted_score']:.2%}."]
    lines+=["","[Protocol](protocol.md) · [Exact fitting and full-game schedules](inputs.json) · [Matched lineups, scores and transcripts](selection.json) · [Held-out terminal choices](branches.json) · [League outcomes](verified.json)"]
    (s.OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("parity","games","select","screen","report"));p.add_argument("--jobs",type=int,default=24)
    a=p.parse_args();data.init()
    if a.stage=="parity":parity(a.jobs)
    elif a.stage=="games":play_validation(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="report":report()
    else:
        g=exp.games.gate;arm=data.read(s.OUT/"selection.json")["selected"]
        with patch.object(g,"OUT",s.OUT),patch.object(g,"ARM",arm),patch.object(g,"version",version),patch.object(g,"play",league_game):
            g.screen(a.jobs)

