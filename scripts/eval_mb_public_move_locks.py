"""Evaluate public move restrictions on identical native lineups and full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_public_move_locks as study

s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS
compare=study.prior.width.coverage
policy=study.policy


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    with patch.object(s.old.exp.games,"RUN",RUN),patch.object(s.old.exp.games,"policy",policy):s.old.exp.games.game(job)


def games(jobs):
    refs=[OUT/"inputs.json",OUT/"native-requests.json",Path(__file__)]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in matrix for a in ARMS if not path(r,a).exists()]
    rng=np.random.default_rng(824512);s.old.exp.pool(game,[todo[j] for j in rng.permutation(len(todo))],jobs)


def select():
    diag=OUT/"unfiltered";league.write_locked(diag/"inputs.json",data.read(OUT/"inputs.json"))
    with patch.object(compare,"OUT",diag),patch.object(compare,"path",path),patch.object(compare,"ARMS",ARMS):compare.select()
    r=data.read(diag/"selection.json")
    checks={}
    for key in ("choiceLock","publicEncore"):
        checks[key]=[{k:sum(g["audits"][a].get(key+"_"+k,0) for g in r["fixtures"]) for k in ("checks","mismatch","struggle","side0","side1")} for a in range(4)]
    passed={key:all(q["mismatch"]==0 for q in per) for key,per in checks.items()}
    eligible=[a for a,kinds in ((study.CHOICE,("choiceLock",)),(study.ENCORE,("publicEncore",)),(study.BOTH,tuple(passed))) if all(passed[k] for k in kinds)]
    pick=max(eligible,key=r["scores"].get) if eligible else None
    r["selected"]=pick if pick and r["scores"][pick]>=r["scores"][study.BASE]+.01-1e-12 else None
    league.write_locked(OUT/"support.json",dict(checks=checks,passed=passed))
    league.write_locked(OUT/"selection.json",r);print(r["scores"],r["selected"],checks,flush=True)


def version(arm,seed):
    refs=[OUT/"selection.json",OUT/"game-lock.json",study.helper(arm),study.ongoing.archived.modelpath(seed,study.ongoing.archived.JOINT)]
    dest=OUT/"versions"/f"{arm}-{seed}.json";league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs});return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,k,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(k,arm,own,foe,{})
        return data.context.ORIGINAL(mode,k,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=study.prior.heads.compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    a=data.read(OUT/"selection.json")["selected"]
    if a:
        e=panel.league_eval
        ds={"screen":e.compare(e.label(study.BASE),e.label(a),"screen",list(data.SEEDS))}
        if data.read(OUT/"verified.json")["confirmation"]:
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):ds["confirmation"]=e.compare(e.label(study.BASE),e.label(a),"confirmation",list(data.SEEDS))
        league.write_locked(OUT/"against-guided.json",ds)


def report():
    assert all((RUN/f"{k}.status").read_text().strip()=="0" for k in ("lock","games","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json");sup=data.read(OUT/"support.json")
    labels=("Original joint proposer","Restore Choice lock","Restore Encore","Restore both")
    md=["# How often do public move locks change the outcome?","",
        "The trained proposer and final search selector were identical across all players. Only the reconstruction of publicly identified move restrictions changed. Native BC submitted exactly the same four Pokémon in every matched game.","",
        "| Simulator state | Full-game weighted score | Difference vs original, points [paired 95%] |","|---|---:|---:|"]
    for a,label in zip(ARMS,labels,strict=True):
        d=r["paired"].get(a+"/"+study.BASE);delta="Reference" if not d else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        md.append(f"| {label} | {r['scores'][a]:.2%} | {delta} |")
    md+=["","| Inference on original player's states | Learner legal requests checked | Excluded a legal native move | Struggle | Opponent active-slot exposures |","|---|---:|---:|---:|---:|"]
    for k,title in (("choiceLock","Choice"),("publicEncore","Encore")):
        z=sup["checks"][k][0];md.append(f"| {title} | {z['checks']} | {z['mismatch']} | {z['struggle']} | {z['side1']} |")
    md+=["",f"The selection decision was {r['selected'] or 'no correction advanced'}.",
         "The deterministic native probe reproduced the active move lists, Encore expiration and Choice reset on switching. The public-trajectory audit independently compared the inferred lock to the learner's actual legal request.",""]
    for k in ("screen","confirmation"):
        if v[k]:md.append(f"{k.capitalize()} score over {v[k]['games']:,} games was {v[k]['weighted_score']:.2%}.")
    md+=["[All teams and native lineups](team-matrix.md) · [Native requests](native-requests.json) · [Legal-support audit](support.json) · [Study protocol](protocol.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)
    matrix=study.prior.heads.matrix_report
    with patch.object(matrix.exp,"OUT",OUT):matrix.main()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("games","select","screen","report"));p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args();data.init()
    if a.stage=="games":games(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

