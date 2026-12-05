"""Apply the precommitted branch gate and verify eligible decomposed joint policies in full games."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mb_separated_joint_credit as study
from compare_mb_benchmark_league import compare
from eval_mb_joint_iql import PARENT, label, verify

data=study.data
league=data.league


def play(job):
    arm,task=job
    def factory(kind,seed,own,foe,role,checkpoint=None):
        if role!="candidate" or arm=="parent":
            return study.ORIGINAL(kind,seed,own,foe,role,checkpoint)
        return study.policy(seed,own,foe,kind,arm)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def run(arms,panel,workers):
    work=[]
    for arm in arms:
        ck=None if arm=="parent" else str(study.checkpoint("{seed}"))
        args=SimpleNamespace(mode="heuristic",label=PARENT if arm=="parent" else label(arm),
            seeds=data.SEEDS,checkpoint=ck,panel=panel)
        _,games=league.prepare(args)
        work.extend((arm,t) for t in games)
    work.sort(key=lambda x:(-league.OPPONENTS.index(x[1][6]),x[1][4],x[0]))
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),initializer=data.probe.init) as pool:
        for n,_ in enumerate(pool.map(play,work),1):
            if n%64==0 or n==len(work):
                print(n,"/",len(work),flush=True)


def main(jobs):
    data.probe.init()
    validation=data.read(study.OUT/"validation.json")
    files=(Path(__file__),Path(study.__file__),study.OUT/"inputs.json",study.OUT/"validation.json",
           league.OUT/"weights.json",*[study.checkpoint(s) for s in data.SEEDS])
    lock={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in files}
    league.write_locked(study.OUT/"eval-inputs.json",lock)
    result=dict(promote_both=validation["promote_both"],summary=validation["summary"])
    if validation["promote_both"]:
        run(study.ARMS,"screen",jobs)
        scores={a:verify(a,"screen",640) for a in study.ARMS}
        result["screen"]=scores
        result["paired_arms"]=compare(label(study.ARMS[0]),label(study.ARMS[1]),"screen",list(data.SEEDS))
        promoted=[a for a in study.ARMS if scores[a]["weighted_score"]>=.70]
        if promoted:
            run(["parent",*promoted],"full",jobs)
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):
                result["confirmation"]={a:verify(a,"confirmation",1280) for a in promoted}
    assert all(league.v1.filehash(league.ROOT/p)==sha for p,sha in lock.items())
    league.v1.save(study.OUT/"verified.json",result)
    print("passed branch screen",validation["promote_both"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=12)
    main(ap.parse_args().jobs)

