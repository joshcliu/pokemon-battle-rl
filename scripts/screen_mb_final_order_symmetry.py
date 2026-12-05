"""Load the slot-averaged final actor inside each spawned league worker."""
import argparse
from pathlib import Path
from unittest.mock import patch

import mb_final_order_symmetry as study

data,league = study.data,study.league


def play(job):
    arm,t = job
    if arm=="parent":
        return study.s.old.base.labels.inc.ev.play(job)
    assert arm in study.ARMS[2:]
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return study.policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(t)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=40)
    a = p.parse_args()
    data.init()
    league.write_locked(study.OUT/"league-worker.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f)
                         for f in (Path(__file__),Path(study.__file__),study.OUT/"inputs.json",study.OUT/"selection.json")})
    panel = study.previous.prior.panel
    with patch.object(panel,"OUT",study.OUT),patch.object(panel,"version",study.version),patch.object(panel,"benchmark",play):
        panel.screen(a.jobs)
    arm=data.read(study.OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        league.write_locked(study.OUT/"against-slot-average.json",e.compare(e.label(study.study.FIXED),e.label(arm),"screen",list(data.SEEDS)))

