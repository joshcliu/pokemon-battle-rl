"""Evaluate selective joint policies once per decision on fixed preview-to-end fixtures."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import train_mb_first_disagreement as fit

study,data,league,s,OUT,ARMS=fit.study,fit.data,fit.league,fit.s,fit.OUT,fit.ARMS
RUN,ev=study.RUN,study.parent.ev
TITLES=("Incumbent search","Ungated joint PPO","Uniform-disagreement training","First-disagreement training")


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",fit.policy):runner.game(job)


def games(stage,jobs):
    arms=ARMS[:2] if stage=="controls" else ARMS[2:]
    refs=[OUT/"inputs.json",Path(__file__),Path(fit.__file__),Path(study.__file__)]
    if stage!="controls":refs.extend(OUT/(a+".json") for a in arms)
    league.write_locked(OUT/(stage+"-lock.json"),study.h.j.manifest(refs))
    tasks=[(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(5912048)
    s.old.exp.pool(game,[tasks[j] for j in rng.permutation(len(tasks))],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        records=[data.read(path(r,a)) for a in ARMS]
        assert all(all(v[k]==z for k,z in r.items()) and v["lineup"]==records[0]["lineup"] and v["opp_lineup"]==records[0]["opp_lineup"] for v in records)
        rows.append(dict(**r,lineup=records[0]["lineup"],opp_lineup=records[0]["opp_lineup"],scores=[v["score"] for v in records],
                         digests=[v["digest"] for v in records],audits=[v["audit"] for v in records]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    result=ev.statistics(rows,ARMS,weights);z=result["scores"];panels=np.array(result["panels"])
    a=fit.FIRST
    good=(z[a]>=z[study.BASE]+.01-1e-12 and z[a]>max(z[fit.UNIFORM],z[study.PPO])+1e-12 and
          np.all(panels[:,3]>=panels[:,0]-1e-12) and data.read(OUT/"held.json")["effects"]["first"][a]["delta"]>0)
    result["selected"]=a if good else None
    league.write_locked(OUT/"selection.json",result)


def version(a,k):
    f=OUT/"versions"/f"{a}-{k}.json"
    league.write_locked(f,study.h.j.manifest([OUT/"inputs.json",OUT/(a+".json"),OUT/"games-lock.json",OUT/"selection.json",OUT/"held.json"]))
    return f


def benchmark(job):
    module=ev.previous.old.previous.onpolicy
    with patch.object(module,"policy",fit.policy):module.benchmark(job)


def screen(jobs):
    driver=ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def teams(held,results):
    names=study.c.replication.ev.names
    notes=["# Native team assignments and submitted fours","","Slots follow the roster table. The first two submitted Pokémon lead.","",
           "| Schedule | Seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed |","|---|---:|---|---|---|---|---|---|---:|"]
    files=set()
    for kind,rows in (("Fitting",data.read(OUT/"training-rollins.json")),("Blind decision",held["rows"]),("Full game",results["fixtures"])):
        for r in rows:
            notes.append(f"| {kind} | {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
            files.update((r["own"],r["foe"]))
    notes+=["","| Roster | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 | Slot 6 |","|---|---|---|---|---|---|---|"]
    for f in sorted(files):notes.append("| "+" | ".join((Path(f).stem,*names(f)))+" |")
    (OUT/"teams.md").write_text("\n".join(notes)+"\n")


def report():
    required=("lock","parity","training","held","training-ends","fit","held-ends","held-test","controls","games","select","screen")
    assert all((RUN/(key+".status")).read_text().strip()=="0" for key in required)
    cfg=data.read(OUT/"inputs.json")
    for receipt in (cfg["hashes"],data.read(OUT/"fit-lock.json"),data.read(OUT/"controls-lock.json"),data.read(OUT/"games-lock.json")):
        assert all(league.v1.filehash(data.ROOT/f)==h for f,h in receipt.items())
    z=data.read(OUT/"selection.json");held=data.read(OUT/"held.json");weights=data.read(league.OUT/"weights.json")["weights"]
    for j,a in enumerate(ARMS):
        raw=[data.read(path(r,a)) for r in cfg["matrix"]]
        assert all(v["score"]==r["scores"][j] and v["digest"]==r["digests"][j] for v,r in zip(raw,z["fixtures"],strict=True))
        score=sum(w*np.mean([v["score"] for v in raw if v["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(score,z["scores"][a],rtol=0,atol=1e-12)
    official=ev.official(sys.modules[__name__],z["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(scores=z["scores"],official=official,status={k:0 for k in required}))
    tr=data.read(OUT/"training-counts.json");he=data.read(OUT/"held-counts.json")
    teams(held,z)
    md=["# Training on the first move pair a challenger would change","",
        f"Among {tr['games']:,} complete training-roster games, {tr['eligible']} had an actual disagreement. The first and uniform samplers selected different turns in {tr['different_positions']} games. Each sampler received exactly {tr['nominal_per_sampler']:,} terminal games of feedback. Reuse across shared positions reduced actual simulation to {tr['native_endings']:,} endings. Both learned heads choose from the same original and challenger proposals and commands. Each deployed policy runs one eight-candidate, eight-world, three-turn search.","",
        "| Policy | Gain on first held disagreements, points [95%] | Gain on uniform held disagreements, points [95%] | First 128 | Second 128 | Pooled full-game score | Change vs ordinary search, points [95%] |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for j,(a,name) in enumerate(zip(ARMS,TITLES,strict=True)):
        g=held["effects"];d=z["paired"].get(a+"/"+study.BASE)
        md.append(f"| {name} | {ev.display(g['first'][a])} | {ev.display(g['uniform'][a])} | {z['panels'][0][j]:.2%} | {z['panels'][1][j]:.2%} | {z['scores'][a]:.2%} | {ev.display(d) if d else 'Reference'} |")
    md+=["",f"The directly paired effect of first versus uniform training was {ev.display(z['paired'][fit.FIRST+'/'+fit.UNIFORM])} points. The {he['games']} blind games had {he['eligible']} disagreements, with {he['native_endings']} terminal continuations across both samplers. A game without a differing action contributes zero to each single-decision gain. All 256 full games use reciprocal matchups and native BC preview.","",
         "| Training sampler | Proposer fitting boards | Chooser fitting boards | Proposer targets changed by cross-fitted chooser | Accepted alternative shortlists / offered | Accepted final overrides / offered |","|---|---:|---:|---:|---:|---:|"]
    for k,a in enumerate(ARMS[2:],2):
        f=data.read(OUT/(a+".json"));n=lambda key:sum(r["audits"][k].get(key,0) for r in z["fixtures"])
        md.append(f"| {TITLES[k]} | {f['proposer_boards']} | {f['chooser_boards']} | {f['changed_proposer_targets']} | {n('accepted_shortlists')} / {n('candidate_shortlists')} | {n('accepted_overrides')} / {n('candidate_overrides')} |")
    md+=["",f"The registered promotion decision was **{z['selected'] or 'no candidate advanced'}**. The replay collector reproduced {len(data.read(OUT/'parity.json'))} previously completed full-game transcripts.","",
         "| Opponent | Incumbent | Ungated PPO | Uniform | First |","|---|---:|---:|---:|---:|"]
    for op,v in z["by_opponent"].items():md.append("| "+op+" | "+" | ".join(f"{a:.2%}" for a in np.mean(v,axis=0))+" |")
    for key,res in official.items():md+=["",f"The {key} result was {res['score']:.2%} on {res['games']:,} games. [Official fixtures]({key}-team-matrix.md)"]
    md+=["","[Registered protocol](protocol.md) · [All rosters and submitted fours](teams.md) · [Held choices](held.json) · [Full-game comparisons](selection.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("controls","games","select","screen","report"));ap.add_argument("--jobs",type=int,default=48)
    a=ap.parse_args();data.init()
    if a.stage in ("controls","games"):games(a.stage,a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:{"select":select,"report":report}[a.stage]()

