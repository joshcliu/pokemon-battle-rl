"""Factorial test of native KO state and estimated Last Respects power."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_fallen_allies as study
from report_mb_belief_team_matrix import names

s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS
prior=study.baseline


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",study.policy):runner.game(t)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in rows for a in ARMS if not path(r,a).exists()]
    rng=np.random.default_rng(691815);s.old.exp.pool(game,[todo[i] for i in rng.permutation(len(todo))],jobs)


def select():
    with patch.object(prior,"ARMS",ARMS),patch.object(prior,"OUT",OUT),patch.object(prior,"path",path):prior.select()
    sel=data.read(OUT/"selection.json");delta=0.;boot=np.zeros(24000)
    rng=np.random.default_rng(914721)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in sel["fixtures"] if r["op"]==op]
        ds=[]
        for k in sorted({r["index"] for r in group}):
            a,b=[r for r in group if r["index"]==k]
            vals=np.mean([a["scores"],b["scores"]],axis=0)
            ds.append(vals[3]-vals[2]-vals[1]+vals[0])
        x=np.asarray(ds);delta+=w*x.mean();boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    league.write_locked(OUT/"interaction.json",dict(delta=delta,ci=np.quantile(boot,[.025,.975]).tolist()))


def version(arm,seed):
    files=[OUT/"inputs.json",OUT/"selection.json",RUN/f"{arm}.cjs",study.parent.incumbent.fit.path(seed,study.BASE)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files});return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return study.policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=study.parent.incumbent.prior.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        league.write_locked(OUT/"against-selector.json",e.compare(e.label(study.BASE),e.label(arm),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/(k+".status")).read_text())==0 for k in ("lock","games","select","screen"))
    sel=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    labels=("Original PPO selector","Restore prior KOs in simulated damage","Correct KO-dependent move ranking","Both corrections")
    md=["# Should the search world remember previous knockouts?","",
        "The native simulator powers Last Respects from the number of fallen allies. The archived planner's reconstructed worlds started that counter at zero. Direct simulator checks verified 50, 100 and 150 base power after zero, one and two prior KOs on either side. All model checkpoints were frozen.","",
        "| Candidate | Weighted full-game score | Change vs original, points [paired 95%] | Requests with an affected active move |","|---|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,labels,strict=True)):
        d=sel["paired"].get(a+"/"+study.BASE)
        diff="—" if not d else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        audits=[r["audits"][i] for r in sel["fixtures"]]
        num="—" if i==0 else f"{sum(x.get('active_power_changed',0) for x in audits)} / {sum(x.get('requests_seen',0) for x in audits)}"
        md.append(f"| {title} | {sel['scores'][a]:.2%} | {diff} | {num} |")
    q=data.read(OUT/"interaction.json");lo,hi=q["ci"]
    md+=["",f"The interaction was {100*q['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}].",
         "",f"Selected for the full league: {sel['selected'] or 'no alternative'}.",
         f"640-game frozen score: {v['screen']['weighted_score']:.2%}." if v["screen"] else "",
         f"Independent 1,280-game score: {v['confirmation']['weighted_score']:.2%}." if v["confirmation"] else "",
         "","[Protocol](protocol.md) · [All fixtures and choices](selection.json) · [Exact team matrix and move incidence](team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    table=["# Teams and availability of Last Respects","","Each row shows both native lineups. A name in the final column identifies a fielded Pokémon with Last Respects in its open-sheet moves.","",
        "| Seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed | Last Respects in the battle |","|---|---|---|---|---|---|---|---|---|"]
    for r in sel["fixtures"]:
        exposed=[]
        for team,line in ((r["own"],r["lineup"]),(r["foe"],r["opp_lineup"])):
            from poke_env.teambuilder import Teambuilder
            mons=Teambuilder.parse_showdown_team((data.ROOT/team).read_text())
            for c in line:
                mon=mons[int(c)-1]
                if any(str(move).lower().replace(" ","")=="lastrespects" for move in mon.moves):
                    exposed.append(f"{Path(team).stem} {mon.species or mon.nickname}")
        table.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} | {', '.join(exposed) or '—'} |")
    table+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("games","select","screen","report"));p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args();data.init()
    if a.stage=="games":games(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

