"""Deploy only public inputs when testing a student of an advance-information joint policy."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import train_mb_privileged_joint as trainer

study=trainer.study
data=study.data
ev=study.ev
league=study.league
reference=study.reference


def policy(seed,own,foe,arm):
    ordinary=study.public_policy(seed,own,foe)
    state=data.read(trainer.filename(seed))["model"]
    def act(m,v,raw):
        def plan(*args):
            r,rec=data.old.search_value.capture(*args)
            if rec is None:return r
            sem=study.semantic(seed,raw,rec["actions"])
            u,i,_=trainer.design(sem,rec["features"],rec["actions"])
            j=trainer.choose(rec["base"],u,i,state,arm)
            return dict(r,action=rec["actions"][j])
        with patch.object(league,"plan",plan):return ordinary(m,v,raw)
    return act


def version(arm,s):
    refs=[Path(__file__),Path(trainer.__file__),Path(study.__file__),study.OUT/"selection.json",study.OUT/"protocol.md",
          study.OUT/"fit-inputs.json",trainer.filename(s),reference.pair.OUT/"versions"/f"jointmarginal-{s}.json"]
    dest=study.OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    def factory(kind,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(kind,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe,arm)
    with patch.object(league,"battle_policy",factory):league.play(task)


def main(jobs):
    selected=data.read(study.OUT/"selection.json")
    def run(arm,panel):
        with patch.object(reference,"pair",SimpleNamespace(OUT=study.OUT)),patch.object(reference,"play",play),patch.object(reference,"version",version):
            reference.run(arm,panel,jobs)
    out={}
    for a in selected["promoted"]:
        run(a,"screen")
        r=ev.evaluation.verify(a,"screen",640)
        r["against_public"]=ev.evaluation.compare(ev.evaluation.label("jointmarginal"),ev.evaluation.label(a),"screen",list(data.SEEDS))
        confirm=None
        if r["weighted_score"]>=.7:
            run(a,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirm=ev.evaluation.verify(a,"confirmation",1280)
        out[a]=dict(screen=r,confirmation=confirm)
    league.v1.save(study.OUT/"verified.json",dict(results=out))
    print({a:r["screen"]["weighted_score"] for a,r in out.items()},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=20)
    args=ap.parse_args();data.init();main(args.jobs)

