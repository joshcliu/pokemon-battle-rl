"""Evaluate the 2 x 2 PPO training factorial on new reciprocal full-game matchups."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_belief_action_ppo as old
import mb_belief_training_factorial as study

exp,data,league=study.exp,study.data,study.league
ARMS=study.ARMS
NAMES=("Incumbent","Terminal PPO","Auxiliary loss only","Forecast input only","Both loss and input")


def path(r,a):
    return study.RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(exp.games,"RUN",study.RUN),patch.object(exp.games,"policy",study.policy):
        exp.games.game(t)


def collect(arms,jobs):
    matrix=data.read(study.OUT/"inputs.json")["matrix"]
    refs=[Path(__file__),Path(study.__file__),study.OUT/"inputs.json"]
    for a in arms:
        if a=="incumbent":
            refs.extend(exp.inc.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS)
        else:
            refs.extend((study.checkpoint(a,s,exp.UPDATES) if a in study.NEW else study.SOURCE_CKPT(s,a,exp.UPDATES)) for s in data.SEEDS)
    name="new" if arms==study.NEW else "original"
    league.write_locked(study.OUT/f"checkpoints-{name}.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    tasks=[(r,a) for r in matrix for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(8422777)
    exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def select():
    rows=[]
    for r in data.read(study.OUT/"inputs.json")["matrix"]:
        results=[data.read(path(r,a)) for a in ARMS];first=results[0]
        assert all(all(g[k]==first[k] for k in (*r,"lineup","opp_lineup")) for g in results)
        rows.append(dict(**r,lineup=first["lineup"],opp_lineup=first["opp_lineup"],scores=[g["score"] for g in results],digests=[g["digest"] for g in results]))
    weights=data.read(league.OUT/"weights.json")["weights"];avg=np.zeros(5);boot=np.zeros((24000,5))
    by_op={};by_seed={s:np.zeros(5) for s in data.SEEDS};rng=np.random.default_rng(4982082)
    for op,w in weights.items():
        sub=[r for r in rows if r["op"]==op]
        ids=sorted({r["index"] for r in sub})
        pairs=np.stack([np.mean([r["scores"] for r in sub if r["index"]==i],0) for i in ids])
        by_op[op]=pairs.mean(0).tolist();avg+=w*pairs.mean(0)
        boot+=w*pairs[rng.integers(len(ids),size=(len(boot),len(ids)))].mean(1)
        for s in data.SEEDS:by_seed[s]+=w*np.mean([r["scores"] for r in sub if r["seed"]==s],0)
    np.testing.assert_allclose(np.mean(list(by_seed.values()),0),avg)
    comp={}
    for i,j,k in ((1,0,ARMS[1]),(2,0,ARMS[2]),(3,0,ARMS[3]),(4,0,ARMS[4]),
                  (2,1,"loss_with_input_off"),(4,3,"loss_with_input_on"),(3,1,"input_with_loss_off"),(4,2,"input_with_loss_on")):
        comp[k]=old.contrast(boot,avg,i,j)
        comp[k].update(improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    vector=np.array([0,1,-1,-1,1])
    comp["interaction"]=dict(delta=float(avg@vector),interval=np.quantile(boot@vector,[.025,.975]).tolist())
    best=1+int(avg[1:].argmax());selected=ARMS[best] if avg[best]-avg[0]>=.01 else None
    league.write_locked(study.OUT/"selection.json",dict(order=ARMS,selected=selected,scores=dict(zip(ARMS,avg.tolist())),paired=comp,
                        by_opponent=by_op,by_seed={s:v.tolist() for s,v in by_seed.items()},fixtures=rows))
    print(dict(zip(ARMS,avg.tolist())),selected,flush=True)


def version(arm,seed):
    refs=[study.OUT/f"checkpoints-{'new' if arm in study.NEW else 'original'}.json",study.OUT/"selection.json"]
    refs.append(study.checkpoint(arm,seed,exp.UPDATES) if arm in study.NEW else study.SOURCE_CKPT(seed,arm,exp.UPDATES))
    p=study.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs});return p


def league_game(t):
    arm,task=t
    if arm=="parent":return exp.inc.ev.play(t)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return study.policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(task)


def screen(jobs):
    arm=data.read(study.OUT/"selection.json")["selected"]
    if arm==study.FULL:
        source=data.read(exp.OUT/"verified.json")
        assert source["screen"]["games"]==640
        league.write_locked(study.OUT/"verified.json",dict(**source,reused=str((exp.OUT/"verified.json").relative_to(data.ROOT))))
        return
    g=exp.games.gate
    with patch.object(g,"OUT",study.OUT),patch.object(g,"ARM",arm),patch.object(g,"version",version),patch.object(g,"play",league_game):
        g.screen(jobs)


def report():
    stages=("lock","parity","training","original_games","new_games","select","screen")
    statuses={k:int((study.RUN/f"{k}.status").read_text()) for k in stages}
    assert not any(statuses.values())
    inputs=data.read(study.OUT/"inputs.json")
    budgets={}
    for a in study.NEW:
        for seed in data.SEEDS:
            r=[data.read(study.OUT/a/"updates"/study.FULL/f"{seed}-{u}.json") for u in range(1,exp.UPDATES+1)]
            assert sum(x["episodes"] for x in r)==256 and all(x["paired_outcomes"]==0 for x in r)
            assert all(all(all(ep[k]==v for k,v in scheduled.items()) for ep,scheduled in zip(x["fixtures"],schedule,strict=True)) for x,schedule in zip(r,inputs["rounds"][str(seed)],strict=True))
            budgets[f"{a}-{seed}"]=dict(games=sum(x["episodes"] for x in r),decisions=sum(x["decisions"] for x in r))
    s=data.read(study.OUT/"selection.json");g=data.read(study.OUT/"verified.json")
    lines=["# Which part of joint PPO helps on fresh teams?","",
        "Every policy chooses a joint command for both allies after the same incumbent search. All four PPO cells began from the same publicly pretrained weights. Each played 256 opening games per seed in four rounds. We varied whether revealed opposing actions train the shared network and whether the allied move scorer can read its predicted opposing-action embedding. The four cells have the same terminal win reward, updates, action temperature, training matchups and native previews.","",
        "| Auxiliary forecast loss | Forecast input masked | Forecast input present |","|---|---:|---:|",
        f"| Off | {s['scores'][study.TERMINAL]:.2%} | {s['scores'][study.INPUT]:.2%} |",
        f"| On | {s['scores'][study.LOSS]:.2%} | {s['scores'][study.FULL]:.2%} |","",
        f"The incumbent scored {s['scores']['incumbent']:.2%} in the same 128 games. The new panel has 64 previously unused reciprocal roster pairs, 32 games per checkpoint seed and five frozen opponents.","",
        "| Matched comparison | Difference, percentage points [95%] | Improved / worsened fixtures |","|---|---:|---:|"]
    contrasts=(("Turn on loss, input masked","loss_with_input_off"),("Turn on loss, input present","loss_with_input_on"),
               ("Turn on input, loss off","input_with_loss_off"),("Turn on input, loss on","input_with_loss_on"),("Interaction of both factors","interaction"))
    for title,key in contrasts:
        v=s["paired"][key];lo,hi=v["interval"];rev=f"{v['improved']} / {v['worsened']}" if "improved" in v else "—"
        lines.append(f"| {title} | {100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {rev} |")
    if g["screen"]:
        lines+=["",f"The promoted checkpoint scored {g['screen']['weighted_score']:.2%} in the fixed 640-game league."]
        if "reused" in g:lines+=["This was the same previously evaluated checkpoint and league schedule."]
    else:
        lines+=["","No policy gained the full point required for league promotion."]
    if g["confirmation"]:lines+=["",f"Independent confirmation scored {g['confirmation']['weighted_score']:.2%} on 1,280 games."]
    lines+=["","The paired intervals resample entire reciprocal pairs within opponent and condition on the four checkpoints. Both the input-only and loss-only treatments change the full training trajectory after the initially shared batches.","",
            "[Protocol](protocol.md) · [Exact rosters, sides, seeds and training schedule](inputs.json) · [All submitted fours and game outcomes](selection.json) · [Optimizer parity](parity.json) · [Run and budget checks](audit.json) · [Frozen league](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(lines)+"\n")
    league.write_locked(study.OUT/"audit.json",dict(stages=statuses,budgets=budgets))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("original_games","new_games","select","screen","report"));p.add_argument("--jobs",type=int,default=28)
    a=p.parse_args();data.init()
    if a.stage=="original_games":collect(("incumbent",study.TERMINAL,study.FULL),a.jobs)
    elif a.stage=="new_games":collect(study.NEW,a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

