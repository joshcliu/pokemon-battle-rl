"""Pool two disjoint policy evaluations and replay the first changed order on the second."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import audit_mb_physical_joint_components as first
import mb_late_joint_ppo as later

data,league,s=later.data,later.league,later.s
OUT,RUN=later.OUT,later.RUN


def one_path(r):
    return RUN/"first-change"/f"{r['index']}-{r['direction']}.json"


def replay_row(row):
    r=dict(row,scores=[row["scores"][0],None,row["scores"][1]],digests=[row["digests"][0],None,row["digests"][1]])
    with patch.object(first,"one_path",one_path):first.intervene(r)


def collect(jobs):
    rows=data.read(OUT/"selection.json")["fixtures"]
    changed=[r for r in rows if r["digests"][0]!=r["digests"][1]]
    s.old.exp.pool(replay_row,[r for r in changed if not one_path(r).exists()],jobs)


def report():
    assert (RUN/"new-replays.status").read_text().strip()=="0"
    weights=data.read(league.OUT/"weights.json")["weights"]
    source=[data.read(d/"selection.json")["fixtures"] for d in (first.OUT,OUT)]
    pairs=[{tuple(sorted((r["own"],r["foe"]))) for r in panel} for panel in source];assert all(len(x)==128 for x in pairs) and not pairs[0]&pairs[1]
    rng=np.random.default_rng(9037014)
    samples=np.zeros((2,16000,3));rates=np.zeros((2,3));groups=[];exact=[]
    for j,panel in enumerate(source):
        rows=[];counts=Counter()
        for r in panel:
            learner=2 if j==0 else 1;v=r["scores"];y=v[0]
            if r["digests"][0]!=r["digests"][learner]:
                f=(STORED(r) if j==0 else one_path(r));rec=data.read(f)
                assert rec["hashes"]==[r["digests"][0],r["digests"][learner]]
                assert [rec["scores"][0],rec["scores"][2]]==[v[0],v[learner]]
                y=rec["scores"][1];early=rec["before"]["turn"]<=2
                counts["changed"]+=1;counts["early"]+=int(early)
                counts["early_improved"]+=int(early and y>v[0]);counts["early_worsened"]+=int(early and y<v[0])
            rows.append(dict(**{k:r[k] for k in ("panel","index","direction","op","seed","own","foe","lineup","opp_lineup","sim","seat")},
                              results=[v[0],y,v[learner]]))
        for half in (0,1):
            for op,w in weights.items():
                cells=[r for r in rows if r["op"]==op and r["panel"]==half]
                matched=[]
                for ix in sorted({r["index"] for r in cells}):
                    a,b=sorted((r for r in cells if r["index"]==ix),key=lambda t:t["direction"])
                    assert (a["seed"],a["own"],a["foe"])==(b["seed"],b["foe"],b["own"])
                    matched.append(np.mean([a["results"],b["results"]],axis=0))
                x=np.array(matched);rates[j]+=.5*w*x.mean(0)
                samples[j]+=.5*w*x[rng.integers(len(x),size=(samples.shape[1],len(x)))].mean(1)
        groups.append(dict(counts));exact.append(rows)
    def effect(x,boots,j,k):
        return dict(delta=float(x[j]-x[k]),interval=np.quantile(boots[:,j]-boots[:,k],[.025,.975]).tolist())
    estimates=[(rates[k],samples[k]) for k in (0,1)]+[(rates.mean(0),samples.mean(0))]
    stats=[dict(rates=x.tolist(),first_vs_search=effect(x,b,1,0),full_vs_search=effect(x,b,2,0),first_vs_full=effect(x,b,1,2)) for x,b in estimates]
    league.write_locked(OUT/"pooled-replays.json",dict(stats=stats,counts=groups,fixtures=exact))
    md=["# First changed order on two independent full-game panels","",
        "This descriptive analysis followed the primary evaluations. Both panels deployed the same frozen ordinary search and physical-order PPO policies. The 256 reciprocal matchup pairs across panels are distinct. On every different full-game transcript both complete original games reproduced their recorded hashes. The single-order replay changes the first physical decision that differs, then returns to ordinary search.","",
        "| Panel | Games | Ordinary search | First change only | Joint PPO throughout | First vs ordinary, points [95%] | PPO vs ordinary, points [95%] | First vs full PPO, points [95%] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,(name,z) in enumerate(zip(("Physical-order study","Phase replication","Pooled"),stats,strict=True)):
        md.append("| "+name+" | "+str(512 if i==2 else 256)+" | "+" | ".join(f"{x:.2%}" for x in z["rates"])+" | "+
                  " | ".join(later.ev.display(z[k]) for k in ("first_vs_search","full_vs_search","first_vs_full"))+" |")
    md+=["","| Panel | Changed transcripts | First change by turn two | Early first change improved / worsened |","|---|---:|---:|---:|"]
    for name,g in zip(("Physical-order study","Phase replication"),groups,strict=True):
        md.append(f"| {name} | {g['changed']} | {g['early']} | {g.get('early_improved',0)} / {g.get('early_worsened',0)} |")
    md+=["","The pooled estimate weights both panels equally and resamples reciprocal pairs within each original half and opponent. These retrospective estimates did not affect promotion.","",
        "[Exact replay intervention and fixture outcomes](pooled-replays.json) · [First panel and component controls](../"+first.OUT.name+"/components.md) · [Replicated full games and team matrix](teams.md)"]
    (OUT/"pooled-replays.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


STORED=first.one_path

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("collect","report"));a.add_argument("--jobs",type=int,default=40)
    args=a.parse_args();data.init()
    if args.stage=="collect":collect(args.jobs)
    else:report()

