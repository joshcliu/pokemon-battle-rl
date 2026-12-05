"""Compare public and transformer advantage estimates on fixed, matched full games."""
import argparse
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

import train_mb_contextual_move_critic as fit

study,data,league,s=fit.study,fit.data,fit.league,fit.s
OUT,RUN,ARMS=study.OUT,study.RUN,fit.ARMS
ev=study.replication.ev
TITLES=("Original proposer and search","Public, archived boards","Transformer, archived boards",
        "Public, expanded data","Transformer, expanded data")
PARITY="tokencriticidentity"


def path(row,a):
    return RUN/"games"/a/f"{row['index']}-{row['direction']}.json"


def policy(k,arm,own,foe,audit):
    if arm!=PARITY:return fit.policy(k,arm,own,foe,audit)
    player=study.p.previous.Player(k,own,foe,study.BASE,audit)
    def check(m,view,raw):
        a,packet=study.model.observe(player,m,view,raw)
        if packet is not None and (packet["prior"]>0).sum()>1:
            x=study.contextual(raw,view,packet["actions"])
            assert np.isfinite(x).all() and not x[0].any()
            audit["observed"]=audit.get("observed",0)+1
        return a
    return check


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):
        runner.game(job)


def games(kind,jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    arms={"baseline":ARMS[:1],"parity":(PARITY,),"small-games":ARMS[1:3],"large-games":ARMS[3:]}[kind]
    if kind=="parity":
        matrix=[next(r for r in matrix if (r["seed"],r["op"])==(k,op)) for k in data.SEEDS for op in league.OPPONENTS]
    refs=[Path(__file__),Path(fit.__file__),Path(study.__file__),OUT/"inputs.json"]
    refs.extend(fit.checkpoint(a) for a in arms if a not in (study.BASE,PARITY))
    league.write_locked(OUT/(kind+"-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    todo=[(r,a) for r in matrix for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(7255135)
    s.old.exp.pool(game,[todo[j] for j in rng.permutation(len(todo))],jobs)
    if kind=="parity":
        results=[]
        for r in matrix:
            a,b=[data.read(path(r,arm)) for arm in (study.BASE,PARITY)]
            assert all(a[key]==b[key] for key in ("lineup","opp_lineup","digest","score"))
            results.append(dict(index=r["index"],direction=r["direction"],seed=r["seed"],op=r["op"],
                                digest=a["digest"],observed=b["audit"].get("observed",0)))
        assert sum(z["observed"] for z in results)>0
        league.write_locked(OUT/"parity.json",results)


def select():
    weights=data.read(league.OUT/"weights.json")["weights"]
    measured=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        games=[data.read(path(r,a)) for a in ARMS]
        for g in games:
            assert all(g[key]==v for key,v in r.items())
            assert g["lineup"]==games[0]["lineup"] and g["opp_lineup"]==games[0]["opp_lineup"]
        measured.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],scores=[g["score"] for g in games],
                             digests=[g["digest"] for g in games],audits=[g["audit"] for g in games]))
    result=ev.ev.statistics(measured,ARMS,weights)
    held=data.read(OUT/"held.json")["effects"]
    scores=result["scores"];panels=np.asarray(result["panels"])
    ranked=(fit.LARGE_CTX,fit.SMALL_CTX,fit.LARGE_PUBLIC,fit.SMALL_PUBLIC)
    eligible=[a for a in ranked if held[a]["delta"]>0 and scores[a]>=scores[study.BASE]+.01-1e-12
              and np.all(panels[:,ARMS.index(a)]>=panels[:,0]-1e-12)]
    result["selected"]=max(eligible,key=scores.get) if eligible else None
    vals=[dict(row,scores=[0.,row["scores"][4]-row["scores"][3]-row["scores"][2]+row["scores"][1]]) for row in measured]
    result["interaction"]=ev.ev.statistics(vals,("zero","interaction"),weights)["paired"]["interaction/zero"]
    league.write_locked(OUT/"selection.json",result)


def version(a,k):
    refs=[OUT/"selection.json",OUT/"inputs.json",fit.checkpoint(a),OUT/"held.json",Path(fit.__file__),Path(study.__file__)]
    dest=OUT/"versions"/f"{a}-{k}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def benchmark(job):
    module=ev.ev.previous.old.previous.onpolicy
    with patch.object(module,"policy",policy):module.benchmark(job)


def screen(jobs):
    driver=ev.ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def team_matrix(cfg,held,sel):
    md=["# Team and lineup assignments", "",
        "Slots follow the six shown at the bottom. The first two digits lead. Each evaluation half uses reciprocal team assignments.", "",
        "| Cohort | Model seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle RNG |",
        "|---|---:|---|---|---|---|---|---|---:|"]
    teams=set()
    for label,rows in (("Archive",cfg["archive"]),("Fitting from preview",data.read(OUT/"training-boards.json")),
                       ("Blind single decision",held["rows"]),("Full games",sel["fixtures"])):
        for r in rows:
            teams.update((r["own"],r["foe"]))
            md.append(f"| {label} | {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    md+=["","| Team | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 | Slot 6 |","|---|---|---|---|---|---|---|"]
    for f in sorted(teams):md.append("| "+" | ".join([Path(f).stem,*ev.names(f)])+" |")
    (OUT/"teams.md").write_text("\n".join(md)+"\n")


def report():
    keys=("lock","rollin-parity","archive","training","training-ends","held","held-ends","small","large","held-test",
          "baseline","parity","small-games","large-games","select","screen")
    assert all((RUN/(key+".status")).read_text().strip()=="0" for key in keys)
    cfg=data.read(OUT/"inputs.json")
    repair=data.read(OUT/"rollin-repair.json")
    for key,h in cfg["hashes"].items():
        f=data.ROOT/key
        if f==Path(study.__file__):
            assert h==repair["registered"]==league.v1.filehash(OUT/"registered-source"/f.name)
            assert repair["executed"]==league.v1.filehash(f)
        else:assert league.v1.filehash(f)==h
    for stage in ("small-fit","large-fit","baseline","parity","small-games","large-games"):
        manifest=data.read(OUT/(stage+"-lock.json"))
        assert all(league.v1.filehash(data.ROOT/f)==h for f,h in manifest.items())
    weights=data.read(league.OUT/"weights.json")["weights"]
    r=data.read(OUT/"selection.json");held=data.read(OUT/"held.json")
    for j,a in enumerate(ARMS):
        records=[data.read(path(row,a)) for row in cfg["matrix"]]
        value=sum(w*np.mean([z["score"] for z in records if z["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(value,r["scores"][a],atol=1e-12,rtol=0)
        assert all(row["score"]==g["scores"][j] and row["digest"]==g["digests"][j] for row,g in zip(records,r["fixtures"],strict=True))
    official=ev.ev.official(sys.modules[__name__],r["selected"],weights)
    counts=data.read(OUT/"training-counts.json");test=data.read(OUT/"held-counts.json")
    league.write_locked(OUT/"recount.json",dict(scores=r["scores"],official=official))
    team_matrix(cfg,held,r)
    md=["# Using transformer battle-state features to estimate when to override search","",
        f"From {counts['scheduled']} new fitting games, {counts['eligible']} produced a position with a distinct alternative. Four draws per distinct physical move supplied {counts['native_endings']:,} new native battle endings. The original 128 positions supplied 2,240 endings. Each large critic saw both sources. All four challengers use the same PPO proposer and original eight-candidate, eight-world, three-turn search. The critic receives the public board at the current decision.", "",
        "| Critic | Fitting boards with contrasts | Feature width | Held error | Overrides / 80 held games | Held single-move gain, points [95%] | Full-game score | Change vs incumbent, points [95%] | Overrides / opportunities in full games |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    md.append(f"| Original search | — | — | {held['mse'][0]:.4f} | 0 | Reference | {r['scores'][ARMS[0]]:.2%} | Reference | — |")
    for j,a in enumerate(ARMS[1:],1):
        m=data.read(fit.checkpoint(a));tot=lambda k:sum(z["audits"][j].get(k,0) for z in r["fixtures"])
        overrides=sum(z["choice"][j-1]!=0 for z in held["rows"])
        md.append(f"| {TITLES[j]} | {m['boards']} | {m['width']} | {held['mse'][j]:.4f} | {overrides} | {ev.ev.display(held['effects'][a])} | {r['scores'][a]:.2%} | {ev.ev.display(r['paired'][a+'/'+study.BASE])} | {tot('critic_overrides')} / {tot('critic_offers')} |")
    md+=["",f"The single-turn assessment used {test['native_endings']:,} independent game endings on {test['eligible']} eligible positions from {test['scheduled']} validation games. Keeping search is scored as zero gain. Amending a move after observing three draws and scoring the choice on three different draws gave {ev.ev.display(held['effects']['future'])} points. This measures single-turn opportunity and uses information unavailable during play.", "",
         f"At the original data size, adding the transformer representation changed weighted full-game score by {ev.ev.display(r['paired'][fit.SMALL_CTX+'/'+fit.SMALL_PUBLIC])} points. With the expanded fitting data the change was {ev.ev.display(r['paired'][fit.LARGE_CTX+'/'+fit.LARGE_PUBLIC])}. The representation-by-data interaction was {ev.ev.display(r['interaction'])} points.", "",
         f"The locked decision was **{r['selected'] or 'no candidate advanced'}**. All full-game estimates use 256 matches from native BC preview on 128 pairs with both teams swapped. Paired intervals resample the team pair within opponent and half. The four frozen backbones share each fitted critic. The large treatment jointly changes the number of boards and the source of the new positions.", "",
         "| Opponent | Original | Public small | Transformer small | Public large | Transformer large |","|---|---:|---:|---:|---:|---:|"]
    for op,values in r["by_opponent"].items():
        md.append("| "+op+" | "+" | ".join(f"{z:.2%}" for z in np.mean(values,axis=0))+" |")
    for key,z in official.items():
        md+=["",f"The {key} result was {z['score']:.2%} on {z['games']:,} frozen games. [Exact frozen matchups]({key}-team-matrix.md)"]
    md+=["",f"The collector initially closed a shared simulator. Giving each roll-in its own process reproduced {len(repair['verified'])} earlier samples, including the observed board, submitted fours and terminal reward. A separate identity control reproduced {len(data.read(OUT/'parity.json'))} complete game transcripts while computing the contextual move features.", "",
         "[Protocol](protocol.md) · [All fitting and evaluation rosters and submitted fours](teams.md) · [Held single-turn comparisons](held.json) · [Paired full-game results](selection.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("baseline","parity","small-games","large-games","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=32)
    args=ap.parse_args();data.init()
    if args.stage in ("baseline","parity","small-games","large-games"):games(args.stage,args.jobs)
    elif args.stage=="screen":screen(args.jobs)
    else:{"report":report,"select":select}[args.stage]()

