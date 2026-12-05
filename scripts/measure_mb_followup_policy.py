"""Measure whether joint-order credit changes under the challenger's own continuation."""
import argparse
import itertools
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_mixed_rollin as study

data,league=study.data,study.league
NAME="sketch5-mb-followup-policy"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME


def trials():
    slots=data.read(study.OUT/"matrix.json")["slots"]
    return [r for r in slots if r["mixed"]=="challenger" and
            r["boards"]["incumbent"]["digest"]!=r["boards"]["challenger"]["digest"]]


def path(i,j,k,d):return RUN/"endings"/f"{i}-{j}-{k}-{d}.json"


def collect(task):
    i,j,route,draw=task
    dest=path(*task);audit_file=dest.with_suffix(".audit.json")
    if dest.exists() and audit_file.exists():return
    r=study.root(i,j)
    audit=dict(searched=0,eligible=0,changed_slots=0)
    actor=study.challenger.policy(r["seed"],r["own"],r["foe"],audit)
    # Capture the fully constructed challenger before temporarily binding the continuation factory.
    # This leaves the fixed opponent and the original public forecasting service untouched.
    def checked_path(i,j,k,d):return path(i,j,k,d).with_suffix(".pending.json")
    pending=checked_path(*task)
    if pending.exists() and not audit_file.exists():
        raise RuntimeError(f"Interrupted continuation audit at {pending}")
    if not pending.exists() and not dest.exists():
        with patch.object(study.cross.incumbent,"policy",lambda *args:actor),patch.object(study,"end_path",checked_path):
            study.finish(task)
        league.write_locked(audit_file,audit)
    if pending.exists():pending.replace(dest)
    assert dest.exists() and audit_file.exists()


def prepare():
    selected=trials()
    refs=[Path(__file__),OUT/"protocol.md",study.OUT/"inputs.json",study.OUT/"matrix.json",
          *[study.challenger.OUT/f"actor-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(slots=[{k:r[k] for k in ("index","rep","seed","own","foe","sim","op","seat","lineup","opp_lineup")} for r in selected],
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    return [(r["index"],r["rep"],k,d) for r in selected for k in study.ROUTES for d in range(study.DRAWS)]


def report():
    rows=[];audit_total=dict(searched=0,eligible=0,changed_slots=0)
    for r in trials():
        for route in study.ROUTES:
            old=[];new=[]
            for d in range(4):
                task=(r["index"],r["rep"],route,d);p=path(*task)
                a,b=data.read(study.end_path(*task)),data.read(p)
                assert all(a[k]==b[k] for k in ("index","rep","route","draw","digest","orders"))
                old.append(a["scores"]);new.append(b["scores"]);audit=data.read(p.with_suffix(".audit.json"))
                for k,v in audit.items():audit_total[k]+=v
            old,new=np.array(old),np.array(new);splits=[]
            for first in itertools.combinations(range(4),2):
                test=[i for i in range(4) if i not in first]
                k=int(old[list(first)].mean(0).argmax());l=int(new[list(first)].mean(0).argmax())
                y=new[test].mean(0)
                splits.append([y[k]-y[0],y[l]-y[0],y[l]-y[k],float(k!=l)])
            rows.append(dict(index=r["index"],rep=r["rep"],op=r["op"],route=route,digest=b["digest"],orders=b["orders"],
                incumbent=old.tolist(),challenger=new.tolist(),metrics=np.mean(splits,0).tolist()))
    weights=data.read(league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(782312)
    avg=np.zeros(4);boot=np.zeros((20000,4))
    for op,w in weights.items():
        group={}
        for row in rows:
            if row["op"]==op:group.setdefault(row["index"],[]).append(row["metrics"])
        assert all(len(v)==2 for v in group.values())
        x=np.array([np.mean(v,0) for v in group.values()])
        avg+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    metrics={k:dict(mean=avg[j],interval=np.quantile(boot[:,j],[.025,.975]).tolist())
             for j,k in enumerate(("original_labels","own_labels","own_minus_original","disagreed"))}
    league.write_locked(OUT/"verified.json",dict(metrics=metrics,audit=audit_total,boards=rows))
    def fmt(k):
        a=metrics[k];lo,hi=a["interval"]
        return f"{100*a['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    m=metrics["disagreed"]["mean"]
    md=["# Credit for a joint move under the challenger’s own later play","",
        f"The two continuation teachers selected different orders in {m:.2%} of weighted two-draw comparisons. Choosing an order using challenger continuations changed terminal win score by {fmt('own_minus_original')} percentage points relative to using incumbent continuations. Both choices were measured with fresh challenger continuations from the same positions.",
        "","| Selection draws | Change from keeping the incumbent root order on fresh challenger draws, points [paired 95%] |",
        "|---|---:|",f"| Incumbent plays later turns | {fmt('original_labels')} |",f"| Challenger plays later turns | {fmt('own_labels')} |",
        "",f"This uses {len(rows)} fitting positions from {len(rows)//2} matchups with different public observations after a challenger deviation. Each position had four crossed orders and four new terminal draws per order, for {len(rows)*16:,} new games. After the forced joint order, the challenger changed {audit_total['changed_slots']:,} of {audit_total['eligible']:,} eligible later decisions.",
        "","These matchup intervals measure variation in this selected fitting panel. Full-game policy performance is reported in the paired league study.",
        "","[Matched protocol](protocol.md) · [Exact teams and fours](inputs.json) · [All terminal outcomes and intervals](verified.json) · [Full-game experiment](../sketch5-mb-mixed-rollin/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("collect","report"));p.add_argument("--jobs",type=int,default=21)
    a=p.parse_args();tasks=prepare()
    if a.stage=="collect":
        study.init()
        t=tasks[0]
        smoke=lambda i,j,k,d:RUN/"control"/f"{i}-{j}-{k}-{d}.json"
        with patch.object(study,"end_path",smoke):study.finish(t)
        assert data.read(smoke(*t))==data.read(study.end_path(*t))
        study.pool(collect,tasks,a.jobs)
    else:
        assert int((RUN/"collect.status").read_text())==0
        report()

