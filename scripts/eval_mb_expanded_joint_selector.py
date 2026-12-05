"""Evaluate jointly trained public move selectors from native preview through battle end."""
import argparse
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

import mb_expanded_joint_selector as study
import eval_mb_rollout_precision as ev
from mb_expanded_fallback_receipt import verify_manifest
from report_mb_belief_team_matrix import names

data,league,s=study.data,study.league,study.s
OUT,RUN,ARMS=study.OUT,study.RUN,study.ARMS
TITLES=("Original proposer and search","Separately trained heads","Joint proposer alone",
        "Joint chooser on original shortlist","Both jointly trained heads")


def path(r,a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",study.policy):
        runner.game(job)


def games(controls,jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    arms=ARMS[:1] if controls else ARMS[1:]
    refs=[OUT/"inputs.json",Path(__file__),Path(study.__file__)]
    if not controls:refs.extend(study.modelpath(a) for a in (study.SEP,study.JOINT))
    manifest=OUT/(("controls" if controls else "games")+"-lock.json")
    if manifest.exists():
        existing=data.read(manifest)
        assert set(existing)=={str(f.relative_to(data.ROOT)) for f in refs}
        verify_manifest(OUT,existing)
    else:
        league.write_locked(manifest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    tasks=[(r,a) for r in rows for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(7381051)
    s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(all(v[k]==z for k,z in r.items()) and v["lineup"]==g[0]["lineup"] and v["opp_lineup"]==g[0]["opp_lineup"] for v in g)
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[v["score"] for v in g],
                         digests=[v["digest"] for v in g],audits=[v["audit"] for v in g]))
    w=data.read(league.OUT/"weights.json")["weights"]
    d=ev.statistics(rows,ARMS,w)
    p=np.array(d["panels"]);rates=d["scores"]
    preference=[study.JOINT,study.SEP,study.PROPOSE,study.CHOOSE]
    options=[a for a in preference if rates[a]>=rates[study.BASE]+.01-1e-12 and np.all(p[:,ARMS.index(a)]>=p[:,0]-1e-12)]
    d["selected"]=max(options,key=rates.get) if options else None
    # Difference in the impact of enabling the chooser with and without the fitted proposer.
    vals=[dict(r,scores=[0.,r["scores"][4]-r["scores"][2]-r["scores"][3]+r["scores"][0]]) for r in rows]
    d["interaction"]=ev.statistics(vals,("zero","interaction"),w)["paired"]["interaction/zero"]
    league.write_locked(OUT/"selection.json",d)


def version(a,k):
    ref=[OUT/"selection.json",OUT/"inputs.json",OUT/"games-lock.json",study.modelpath(study.SEP if a==study.SEP else study.JOINT)]
    f=OUT/"versions"/f"{a}-{k}.json"
    league.write_locked(f,{str(x.relative_to(data.ROOT)):league.v1.filehash(x) for x in ref})
    return f


def benchmark(job):
    driver=ev.previous.old.previous.onpolicy
    with patch.object(driver,"policy",study.policy):driver.benchmark(job)


def screen(jobs):
    driver=ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def report():
    assert all((RUN/(k+".status")).read_text().strip()=="0" for k in ("lock","roots","draws","fit","controls","games","select","screen"))
    cfg=data.read(OUT/"inputs.json");r=data.read(OUT/"selection.json");w=data.read(league.OUT/"weights.json")["weights"]
    for manifest in (cfg["hashes"],data.read(OUT/"games-lock.json"),data.read(OUT/"controls-lock.json")):
        verify_manifest(OUT,manifest)
    for j,a in enumerate(ARMS):
        raw=[data.read(path(row,a)) for row in cfg["matrix"]]
        rate=sum(weight*np.mean([g["score"] for g in raw if g["op"]==op]) for op,weight in w.items())
        np.testing.assert_allclose(rate,r["scores"][a],atol=1e-12,rtol=0)
        assert all(g["digest"]==v["digests"][j] and g["score"]==v["scores"][j] for v,g in zip(r["fixtures"],raw,strict=True))
    official=ev.official(sys.modules[__name__],r["selected"],w)
    league.write_locked(OUT/"recount.json",dict(scores=r["scores"],official=official))
    ct=data.read(OUT/"training-counts.json")
    md=["# Can a playable joint selector use the expanded move choices?", "",
        f"The fitting set contained {ct['boards']} distinct boards from training-roster games and {ct['native_endings']:,} matched native endings. Each distinct move received four draws, followed by the deployed original greedy proposer and search. Both treatments were fitted on the same public features and payoff tables. The two-head treatment optimized the return under both learned choices. The separate control held the other decision at its initial distribution for each update.", "",
        "| Policy | First 128 games | Second 128 games | Pooled score | Change vs original, points [95%] | Overrides / available turns |",
        "|---|---:|---:|---:|---:|---:|"]
    for j,(a,title) in enumerate(zip(ARMS,TITLES,strict=True)):
        change=r["paired"].get(a+"/"+study.BASE)
        count=lambda key:sum(row["audits"][j].get(key,0) for row in r["fixtures"])
        md.append(f"| {title} | {r['panels'][0][j]:.2%} | {r['panels'][1][j]:.2%} | {r['scores'][a]:.2%} | {ev.display(change) if change else 'Reference'} | {count('expanded_overrides')} / {count('expanded_available')} |")
    md+=["",f"Joint versus separate training changed full-game score by **{ev.display(r['paired'][study.JOINT+'/'+study.SEP])} points**. Adding the chooser to the joint proposer changed it by {ev.display(r['paired'][study.JOINT+'/'+study.PROPOSE])}. The deployment interaction between the two heads was {ev.display(r['interaction'])} points.", "",
         f"The selection decision was **{r['selected'] or 'no challenger advanced'}**. These are 256 complete games on 128 reciprocal team pairings with new opponent/seed assignments. The two public decision heads are shared across the four PPO backbones. All five players use native BC preview and eight candidates, eight worlds and three turns.", "",
         "| Opponent | Original | Separate heads | Joint proposer | Joint chooser | Both joint |","|---|---:|---:|---:|---:|---:|"]
    for op,mat in r["by_opponent"].items():
        md.append("| "+op+" | "+" | ".join(f"{x:.2%}" for x in np.mean(mat,axis=0))+" |")
    for key,z in official.items():
        md+=["",f"The {key} score was {z['score']:.2%} on {z['games']:,} games. [Exact frozen fixtures]({key}-team-matrix.md)"]
    md+=["", "[Protocol](protocol.md) · [All training and evaluation rosters and native fours](teams.md) · [Paired comparisons](selection.json) · [Pilot on distinct training matchups](../"+study.pilot.NAME+"/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    team=["# All fitting and evaluation teams","", "The four digits are the submitted slots from the respective six. The first two lead.","",
          "| Schedule | Seed | Opponent | Our team | Their team | Our four | Their four | Seat | Battle seed |","|---|---:|---|---|---|---|---|---|---:|"]
    rosters=set()
    for key,rows in (("Fitting",cfg["training"]),("Validation",r["fixtures"])):
        for z in rows:
            rosters.update((z["own"],z["foe"]))
            team.append(f"| {key} | {z['seed']} | {z['op']} | {Path(z['own']).stem} | {Path(z['foe']).stem} | {z['lineup']} | {z['opp_lineup']} | {z['seat']} | {z['sim']} |")
    team+=["","| Team | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 | Slot 6 |","|---|---|---|---|---|---|---|"]
    team.extend("| "+" | ".join([Path(f).stem,*names(f)])+" |" for f in sorted(rosters))
    (OUT/"teams.md").write_text("\n".join(team)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("controls","games","select","screen","report"))
    parser.add_argument("--jobs",type=int,default=32)
    args=parser.parse_args();data.init()
    if args.stage in ("games","controls"):games(args.stage=="controls",args.jobs)
    elif args.stage=="screen":screen(args.jobs)
    else:{"report":report,"select":select}[args.stage]()

