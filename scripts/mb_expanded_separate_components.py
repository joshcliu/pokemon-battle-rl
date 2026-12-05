"""Attribute the nominated separate policy's validation improvement to each trained head."""
import argparse
from pathlib import Path
from unittest.mock import patch

import eval_mb_expanded_joint_selector as ev

m,data,league,s=ev.study,ev.data,ev.league,ev.s
NAME="sketch5-mb-expanded-separate-components"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
PROP,CHOICE="expandedseparateproponly","expandedseparatechoiceonly"
ARMS=m.BASE,PROP,CHOICE,m.SEP


def path(r,a):
    if a in (m.BASE,m.SEP):
        return ev.path(r,a)
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def policy(k,a,own,foe,audit):
    separate=m.modelpath(m.SEP)
    role={PROP:m.PROPOSE,CHOICE:m.CHOOSE}[a]
    with patch.object(m,"modelpath",lambda name:separate):
        return m.policy(k,role,own,foe,audit)


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):
        runner.game(job)


def lock():
    refs=[Path(__file__),OUT/"protocol.md",ev.OUT/"selection.json",ev.OUT/"inputs.json",
          m.modelpath(m.SEP),m.modelpath(m.JOINT),ev.OUT/"fallback-repair.json",Path(m.__file__)]
    league.write_locked(OUT/"inputs.json",dict(matrix=data.read(ev.OUT/"inputs.json")["matrix"],
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    import numpy as np
    jobspec=[(r,a) for r in rows for a in (PROP,CHOICE) if not path(r,a).exists()]
    rng=np.random.default_rng(553931)
    s.old.exp.pool(game,[jobspec[j] for j in rng.permutation(len(jobspec))],jobs)


def report():
    cfg=data.read(OUT/"inputs.json")
    assert all(league.v1.filehash(data.ROOT/f)==h for f,h in cfg["hashes"].items())
    original=data.read(ev.OUT/"selection.json")
    results=[]
    for row,previous in zip(cfg["matrix"],original["fixtures"],strict=True):
        games=[data.read(path(row,a)) for a in ARMS]
        assert all(all(g[k]==v for k,v in row.items()) and g["lineup"]==previous["lineup"] and g["opp_lineup"]==previous["opp_lineup"] for g in games)
        assert all(games[j]["digest"]==previous["digests"][i] for j,i in ((0,0),(3,1)))
        results.append(dict(**row,lineup=previous["lineup"],opp_lineup=previous["opp_lineup"],
                    scores=[g["score"] for g in games],digests=[g["digest"] for g in games],
                    audits=[g["audit"] for g in games]))
    w=data.read(league.OUT/"weights.json")["weights"]
    comp=ev.ev.statistics(results,ARMS,w)
    vals=[dict(r,scores=[0.,r["scores"][3]-r["scores"][2]-r["scores"][1]+r["scores"][0]]) for r in results]
    comp["interaction"]=ev.ev.statistics(vals,("zero","interaction"),w)["paired"]["interaction/zero"]
    league.write_locked(OUT/"effects.json",comp)
    table=["# Which separately trained head changed the result?", "",
           "The original 256-game full-game panel nominated the separately trained pair. This follow-up completed its two missing component controls on exactly the same fixtures. Component effects are conditional on this selection panel.", "",
           "| Fitting objective | Original | Proposer alone | Chooser alone | Both heads | Effect of executing the final chooser, points [95%] |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,report,arms in (("Separate",comp,ARMS),("Joint",original,(m.BASE,m.PROPOSE,m.CHOOSE,m.JOINT))):
        score=report["scores"];a,b,c,d=arms
        table.append("| "+name+" | "+" | ".join(f"{score[v]:.2%}" for v in arms)+f" | {ev.ev.display(report['paired'][d+'/'+b])} |")
    c=comp["paired"][PROP+"/"+m.BASE]
    table+=["",f"The separately trained proposer with fixed search changed score by {ev.ev.display(c)} points from the original. The separate policy's deployment interaction was {ev.ev.display(comp['interaction'])} points.", "",
            "[Exact games and component comparisons](effects.json) · [Original protocol and nominated policy](../"+m.NAME+"/README.md) · [Team matrix](../"+m.NAME+"/teams.md)"]
    (OUT/"README.md").write_text("\n".join(table)+"\n");print("\n".join(table),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","report"))
    p.add_argument("--jobs",type=int,default=32);a=p.parse_args();data.init()
    if a.stage=="games":games(a.jobs)
    else:{"report":report,"lock":lock}[a.stage]()

