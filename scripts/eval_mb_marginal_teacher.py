"""Measure raw versus pooled terminal training labels on the frozen four-seed league."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import train_mb_marginal_teacher as study
from compare_mb_benchmark_league import compare
from eval_mb_seventy import label
from report_mb_benchmark_league import read_rows,score

data=study.data
league=data.league


def play(job):
    parent,task=job
    def factory(kind,seed,own,foe,role,checkpoint=None):
        if parent or role!="candidate":
            return study.parent.ORIGINAL(kind,seed,own,foe,role,checkpoint)
        return study.policy(seed,own,foe,kind)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def evaluate(panel,modes,jobs):
    work=[]
    for mode in modes:
        for parent in ((False,True) if panel=="full" else (False,)):
            ck=None if parent else str(study.checkpoint("{seed}"))
            name="round2-"+mode if parent else label(study.ARM,mode)
            _,tasks=league.prepare(SimpleNamespace(mode=mode,seeds=data.SEEDS,panel=panel,label=name,checkpoint=ck))
            work.extend((parent,t) for t in tasks)
    work.sort(key=lambda x:(-league.OPPONENTS.index(x[1][6]),x[1][4],x[0]))
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.probe.init) as pool:
        for n,_ in enumerate(pool.map(play,work),1):
            if n%64==0 or n==len(work):
                print(n,"/",len(work),flush=True)


def measures(panel,mode,compare_raw):
    name=label(study.ARM,mode);seeds=list(data.SEEDS)
    r=score(name,panel,seeds)
    r["against_parent"]=compare("round2-"+mode,name,panel,seeds)
    if compare_raw:
        r["against_raw"]=compare(label("visitedtransformer",mode),name,panel,seeds)
    n=640 if panel=="screen" else 1280
    assert r["games"]==n
    raw=read_rows(name,panel,seeds)
    w=data.read(league.OUT/"weights.json")["weights"]
    total=sum(w[x["opponent"]]*(1+x["reward"])/2 for x in raw)*len(w)/n
    assert np.isclose(total,r["weighted_score"])
    return r


def main(jobs):
    data.probe.init()
    refs=[Path(__file__),Path(study.__file__),study.OUT/"inputs.json",study.OUT/"validation.json",league.OUT/"weights.json",
          *[study.checkpoint(s) for s in data.SEEDS],*[study.parent.checkpoint(s,"visitedtransformer") for s in data.SEEDS]]
    lock={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in refs}
    league.write_locked(study.OUT/"versions.json",lock)
    evaluate("screen",("actor","heuristic"),jobs)
    if not all(len(list((league.RUN/"games"/label("visitedtransformer",k)).glob("*.json")))>=640 for k in ("actor","heuristic")):
        import time
        while not (data.RUN/"score.status").exists():
            time.sleep(10)
        assert int((data.RUN/"score.status").read_text())==0
    scores={k:measures("screen",k,True) for k in ("actor","heuristic")}
    out=dict(screen=scores,branch_validation=data.read(study.OUT/"validation.json"))
    if scores["heuristic"]["weighted_score"]>=.70:
        evaluate("full",("heuristic",),jobs)
        with patch.dict(league.PANELS,{"confirmation":(5,9)}):
            out["confirmation"]=measures("confirmation","heuristic",False)
    assert all(league.v1.filehash(league.ROOT/p)==sha for p,sha in lock.items())
    league.v1.save(study.OUT/"verified.json",out)
    print([s["weighted_score"] for s in scores.values()],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=18)
    main(ap.parse_args().jobs)

