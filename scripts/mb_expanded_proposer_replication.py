"""Run the separately fitted proposer with fixed search on untouched pairing assignments."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import mb_expanded_separate_components as parts

ev,m,data,league,s=parts.ev,parts.m,parts.data,parts.league,parts.s
NAME="sketch5-mb-expanded-proposer-replication"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,JOINT,SEP=m.BASE,m.PROPOSE,parts.PROP
ARMS=BASE,JOINT,SEP


def pair(row):
    return tuple(sorted((row["own"],row["foe"])))


def lock():
    bank=sorted(data.read(s.OUT/"inputs.json")["validation_teams"])
    recent=[data.read(d/"inputs.json")["matrix"] for d in (m.OUT,m.p.OUT)]
    excluded={pair(r) for group in recent for r in group}
    used=set()
    for f in sorted((data.ROOT/"results").glob("sketch5-mb-*/inputs.json")):
        if f.parent==OUT:continue
        doc=data.read(f)
        if not isinstance(doc,dict):continue
        for field in ("matrix","cases"):
            values=doc.get(field)
            if not isinstance(values,list):continue
            for r in values:
                if isinstance(r,dict) and r.get("own") in bank and r.get("foe") in bank:
                    used.add((r.get("seed"),r.get("op"),pair(r)))
    rng=np.random.default_rng(72616531)
    universe=sorted(set(combinations(bank,2))-excluded)
    rows=[];chosen=set()
    for i in range(128):
        a,b=recent[0][2*i:2*i+2]
        options=[p for p in universe if (a["seed"],a["op"],p) not in used and p not in chosen]
        p=options[int(rng.integers(len(options)))];chosen.add(p)
        own,foe=p if rng.integers(2) else p[::-1]
        for d,t in enumerate((a,b)):
            rows.append(dict(t,own=(own,foe)[d],foe=(foe,own)[d],sim=2039120000+43*i+d))
    assert not chosen&excluded and len(chosen)==128 and len({r["sim"] for r in rows})==256
    cfg=data.read(s.OUT/"inputs.json");dev=data.read(league.v1.OUT/"development.json");rosters=data.read(league.v1.OUT/"rosters.json")
    groups=[bank,cfg["training_teams"],dev["a"]+dev["b"],rosters["test_a"]+rosters["test_b"]]
    hashes=[{league.v1.filehash(data.ROOT/f) for f in group} for group in groups]
    assert all(not a&b for a,b in combinations(hashes,2))
    refs=[Path(__file__),OUT/"protocol.md",parts.OUT/"effects.json",m.OUT/"recount.json",
          m.modelpath(m.SEP),m.modelpath(m.JOINT),m.OUT/"fallback-repair.json",Path(m.__file__),Path(parts.__file__)]
    league.write_locked(OUT/"inputs.json",dict(matrix=rows,recent_pairs_excluded=len(excluded),
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def path(row,a):
    return RUN/"games"/a/f"{row['index']}-{row['direction']}.json"


def policy(k,arm,own,foe,audit):
    if arm==SEP:return parts.policy(k,arm,own,foe,audit)
    return m.policy(k,arm,own,foe,audit)


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(job)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    tasks=[(r,a) for a in ARMS for r in rows if not path(r,a).exists()]
    rng=np.random.default_rng(744336)
    s.old.exp.pool(game,[tasks[j] for j in rng.permutation(len(tasks))],jobs)


def select():
    measured=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(all(c[k]==v for k,v in r.items()) and c["lineup"]==g[0]["lineup"] and c["opp_lineup"]==g[0]["opp_lineup"] for c in g)
        measured.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[c["score"] for c in g],
                             digests=[c["digest"] for c in g]))
    w=data.read(league.OUT/"weights.json")["weights"]
    res=ev.ev.statistics(measured,ARMS,w)
    panels=np.array(res["panels"])
    res["selected"]=SEP if res["scores"][SEP]>=res["scores"][BASE]+.01-1e-12 and np.all(panels[:,2]>=panels[:,0]-1e-12) else None
    league.write_locked(OUT/"selection.json",res)


def version(arm,k):
    assert arm==SEP
    files=[OUT/"selection.json",OUT/"inputs.json",m.modelpath(m.SEP)]
    dest=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def benchmark(job):
    worker=ev.ev.previous.old.previous.onpolicy
    with patch.object(worker,"policy",policy):worker.benchmark(job)


def screen(jobs):
    driver=ev.ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def report():
    assert all((RUN/(key+".status")).read_text().strip()=="0" for key in ("lock","games","select","screen"))
    cfg=data.read(OUT/"inputs.json");r=data.read(OUT/"selection.json")
    assert all(league.v1.filehash(data.ROOT/f)==h for f,h in cfg["hashes"].items())
    w=data.read(league.OUT/"weights.json")["weights"]
    for j,a in enumerate(ARMS):
        raw=[data.read(path(row,a)) for row in cfg["matrix"]]
        np.testing.assert_allclose(sum(weight*np.mean([x["score"] for x in raw if x["op"]==op]) for op,weight in w.items()),
                                   r["scores"][a],atol=1e-12,rtol=0)
        assert all(x["score"]==v["scores"][j] and x["digest"]==v["digests"][j] for x,v in zip(raw,r["fixtures"],strict=True))
    official=ev.ev.official(sys.modules[__name__],r["selected"],w)
    league.write_locked(OUT/"recount.json",dict(scores=r["scores"],official=official))
    md=["# Replicating the proposer without a learned final chooser","",
        f"The two new 128-game panels use 128 different unordered team pairs and exclude all {cfg['recent_pairs_excluded']} distinct pairings from the preceding two 256-game studies. They use the same 58-roster selection bank. We held the eight-slot search procedure and all four frozen PPO backbones fixed.","",
        "| Proposer | First 128 | Second 128 | Pooled score | Difference vs original, points [95%] |","|---|---:|---:|---:|---:|"]
    for j,(a,title) in enumerate(zip(ARMS,("Incumbent","Expanded jointly fitted proposer","Expanded separately fitted proposer"),strict=True)):
        effect=r["paired"].get(a+"/"+BASE)
        md.append(f"| {title} | {r['panels'][0][j]:.2%} | {r['panels'][1][j]:.2%} | {r['scores'][a]:.2%} | {ev.ev.display(effect) if effect else 'Reference'} |")
    md+=["",f"The separate-minus-joint proposer effect was {ev.ev.display(r['paired'][SEP+'/'+JOINT])} points on this prospective replication. The solely eligible separate proposer **{'advanced' if r['selected'] else 'did not advance'}** under its locked rule."]
    for key,z in official.items():
        md+=["",f"The {key} result was {z['score']:.2%} over {z['games']:,} games. [Exact frozen roster matrix]({key}-team-matrix.md)"]
    md+=["","[Protocol](protocol.md) · [All 256 games and native fours](teams.md) · [Original post-selection component test](../"+parts.NAME+"/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    teams=["# Replication fixtures and submitted fours","","| Panel | Seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed | Incumbent / joint / separate |","|---:|---:|---|---|---|---|---|---|---:|---|"]
    for row in r["fixtures"]:
        results=" / ".join({0.:"L",.5:"D",1.:"W"}[z] for z in row["scores"])
        teams.append(f"| {row['panel']+1} | {row['seed']} | {row['op']} | {Path(row['own']).stem} | {Path(row['foe']).stem} | {row['lineup']} | {row['opp_lineup']} | {row['seat']} | {row['sim']} | {results} |")
    teams+=["","| Team | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 | Slot 6 |","|---|---|---|---|---|---|---|"]
    for f in sorted({z[key] for z in r["fixtures"] for key in ("own","foe")}):
        teams.append("| "+" | ".join([Path(f).stem,*ev.names(f)])+" |")
    (OUT/"teams.md").write_text("\n".join(teams)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=48);a=p.parse_args();data.init()
    if a.stage in ("games","screen"):{"games":games,"screen":screen}[a.stage](a.jobs)
    else:{"select":select,"report":report,"lock":lock}[a.stage]()

