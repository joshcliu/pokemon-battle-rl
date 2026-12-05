"""Verify the two terminal credit estimators as full-game joint PPO policies."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_action_value_credit as study
import eval_mb_competitive_final_ppo as panel
from report_mb_belief_team_matrix import names

s,parent,OUT,RUN=study.s,study.parent,study.OUT,study.RUN
data,league=study.data,study.league
ARMS=(study.BASE,*study.ARMS)


def path(r,arm):
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def policy(seed,arm,own,foe,audit):
    if arm==study.BASE:return parent.policy(seed,arm,3,own,foe,audit)
    net=study.learned(seed,arm)
    def score(frames,shared):
        audit["final_choices"]=audit.get("final_choices",0)+len(frames)
        return net(frames).log_softmax(1),torch.zeros(len(frames))
    with patch.object(parent,"frozen",lambda *args:score):
        return parent.policy(seed,parent.ARMS[1],3,own,foe,audit)


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(job)


def games(baseline,jobs):
    refs=[Path(__file__),Path(study.__file__),OUT/"inputs.json"]
    if not baseline:
        refs+= [OUT/"critics.json",*[study.filename(seed,arm) for arm in study.ARMS for seed in data.SEEDS]]
    league.write_locked(OUT/("control-lock.json" if baseline else "learner-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    rows=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in rows for a in ((study.BASE,) if baseline else study.ARMS) if not path(r,a).exists()]
    perm=np.random.default_rng(596845).permutation(len(todo))
    s.old.exp.pool(game,[todo[i] for i in perm],jobs)


def select():
    with patch.object(panel,"OUT",OUT),patch.object(panel,"path",path),patch.object(panel,"ARMS",ARMS):panel.select()


def version(arm,seed):
    refs=[OUT/"learner-lock.json",OUT/"selection.json",study.filename(seed,arm)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):panel.screen(jobs)
    chosen=data.read(OUT/"selection.json")["selected"]
    if chosen:
        e=panel.league_eval
        league.write_locked(OUT/"against-slot-average.json",e.compare(e.label(study.BASE),e.label(chosen),"screen",list(data.SEEDS)))


def report():
    stages={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","critics","fit","baseline","games","select","screen")}
    assert not any(stages.values())
    sel=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json");cr=data.read(OUT/"critics.json")
    fits={a:[data.read(OUT/"updates"/f"{a}-{seed}.json") for seed in data.SEEDS] for a in study.ARMS}
    md=["# Action-dependent credit for the joint PPO actor","",
        f"The fitting set contains {cr['decisions']:,} executed joint choices in {cr['games']} distinct native games. Each terminal predictor scored matchups excluded from its own fit. The inverse-probability cap applied to {cr['clipped']} logged actions. All four seed-specific transformers trained on the pooled fitting experience. The two arms used identical sampling, checkpoints and updates.","",
        "| Training credit | Held-fold Brier on executed moves | Weighted score on 128 full games | Change from fixed policy, points [paired 95%] | Executed overrides / final choices |","|---|---:|---:|---:|---:|"]
    for i,(arm,title) in enumerate(zip(ARMS,("Fixed slot-averaged search","State-value baseline","Action-value baseline"),strict=True)):
        change=bs=count="—"
        if i:
            d=sel["paired"][arm+"/"+study.BASE];lo,hi=d["interval"]
            change=f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            bs=f"{cr['models'][arm]['brier']:.4f}"
            rr=[r["audit"][i] for r in sel["fixtures"]]
            count=f"{sum(x.get('changed',0) for x in rr)} / {sum(x.get('final_choices',0) for x in rr)}"
        md.append(f"| {title} | {bs} | {sel['scores'][arm]:.2%} | {change} | {count} |")
    d=sel["paired"][study.ACTION+"/"+study.STATE];lo,hi=d["interval"]
    md+=["",f"Letting the terminal critic depend on the candidate commands changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. It improved {d['improved']} fixtures and worsened {d['worsened']}. Each game started at native preview.","",
        "Cross-fitting separates a target from its own terminal outcome model. The exploration distribution comes from the archived stochastic policy. Outcome estimates include the choices the logged policy made later in the battle. The actor sees no fitted terminal critic at deployment."]
    if v["screen"]:
        diff=data.read(OUT/"against-slot-average.json");lo,hi=diff["paired_95_ci"]
        md+=["",f"The promoted actor scored {v['screen']['weighted_score']:.2%} on 640 frozen league games. Its paired change from the 66.79% player was {100*diff['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:md+=["","Neither actor cleared the one-point full-game promotion threshold."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Cross-fitted critics and fold sizes](critics.json) · [Full-game outcomes and native fours](selection.json) · [Exact evaluation teams](team-matrix.md) · [Source training rosters and reward per episode](../sketch5-mb-onpolicy-final-critic/training.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    matrix=["# State- versus action-critic team matrix","","The first two digits in each native four are the leads. All arms played identical preview decisions and simulator seeds.","","| Seed | Opponent | Our team | Opposing team | Our four | Their four | Seat | Seed for battle |","|---:|---|---|---|---|---|---|---:|"]
    for r in sel["fixtures"]:
        matrix.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    matrix+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(matrix)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=stages,seeds=list(data.SEEDS),curves={k:[f["curves"] for f in rows] for k,rows in fits.items()}))
    print("\n".join(md[:13]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("baseline","games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=40)
    args=p.parse_args()
    data.init()
    if args.stage in ("baseline","games"):games(args.stage=="baseline",args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

