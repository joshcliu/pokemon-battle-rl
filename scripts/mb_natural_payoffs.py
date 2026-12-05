"""Recover natural-opponent terminal labels from the archived crossed-ally study."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import mb_joint_payoff as study

cross,data,league=study.cross,study.data,study.league
NAME="sketch5-mb-natural-payoffs"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME


def extra_path(i,k,d):return RUN/"missing"/f"{i}-{k}-{d}.json"


def sources(i,k):
    old=cross.root(i);b=study.root(i)["boards"][k];lookup={}
    for key,source in old["boards"].items():
        if source["request"]!=b["request"] or source["digest"]!=b["digest"]:continue
        for j,a in enumerate(source["actions"]):lookup.setdefault(tuple(a),[]).append((key,j))
    known=[lookup.get(tuple(a),[]) for a in b["actions"]]
    assert known[0]
    return known


def restore(task):
    i,k,d=task
    if extra_path(*task).exists():return
    source=cross.root(i);b=study.root(i)["boards"][k];known=sources(i,k)
    old_key,slot=known[0][0]
    extra=[0,*[j for j,refs in enumerate(known) if not refs]]
    assert len(extra)>1
    revised={**source["boards"][old_key],"actions":[b["actions"][j] for j in extra],"orders":[b["orders"][j] for j in extra]}
    row={**source,"boards":{k:revised}}
    # Use the original worker, including its seed derivation, legal action renderer and continuation.
    # The destination is kept separate until the existing command reproduces.
    pending=extra_path(i,k,d).with_suffix(".pending")
    with patch.object(cross,"root",lambda _:row),patch.object(cross,"ending_file",lambda *_:pending):
        cross.finish(task)
    g=data.read(pending)
    original=data.read(cross.ending_file(i,old_key,d))
    assert original["digest"]==g["digest"]==b["digest"] and original["scores"][slot]==g["scores"][0]
    league.write_locked(extra_path(*task),dict(index=i,key=k,draw=d,digest=b["digest"],cols=extra,scores=g["scores"]))


def matrix():
    out=[]
    for r in data.read(study.OUT/"matrix.json"):
        for k in r["boards"]:
            known=sources(r["index"],k)
            out.append(dict(index=r["index"],key=k,held=r["validation"],op=r["op"],
                            known=[[[key,j] for key,j in refs] for refs in known]))
    return out


def values(row):
    b=study.root(row["index"])["boards"][row["key"]];result=[]
    i,k=row["index"],row["key"]
    for d in range(cross.DRAWS):
        cols=[]
        for j,refs in enumerate(row["known"]):
            if refs:
                v=[]
                for old,col in refs:
                    file=data.read(cross.ending_file(i,old,d))
                    assert file["digest"]==b["digest"] and file["orders"][col]==b["orders"][j]
                    v.append(file["scores"][col])
                assert min(v)==max(v);cols.append(v[0])
            else:
                g=data.read(extra_path(i,k,d));assert g["digest"]==b["digest"]
                cols.append(g["scores"][g["cols"].index(j)])
        result.append(cols)
    return result


def run(jobs):
    rows=matrix();files=[Path(__file__),OUT/"protocol.md",study.OUT/"matrix.json",cross.OUT/"collection.json",Path(cross.__file__)]
    league.write_locked(OUT/"inputs.json",dict(files={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files},boards=rows))
    tasks=[(r["index"],r["key"],d) for r in rows if not all(r["known"]) for d in range(cross.DRAWS)]
    study.pool(restore,[t for t in tasks if not extra_path(*t).exists()],jobs)
    result={f"{r['index']}-{r['key']}":values(r) for r in rows}
    reused=sum(sum(bool(ref) for ref in r["known"]) for r in rows)*cross.DRAWS
    total=len(rows)*4*cross.DRAWS
    league.write_locked(OUT/"natural.json",dict(terminal=total,reused=reused,new=total-reused,
                                              parity=len(tasks),outcomes=result))
    print("reused",reused,"new",total-reused,"parity",len(tasks),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=8);run(ap.parse_args().jobs)

