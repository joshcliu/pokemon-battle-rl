"""Give each closing rollout worker its own simulator while preserving every completed label."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import mb_joint_payoff as payoff
import mb_replacement_policy as replacement

ORIGINAL={m.NAME:m.finish for m in (payoff,replacement)}


def independent(task, *, name):
    # Each finish() owns and closes the handle it receives. Bypass the archived
    # single-process cache so the next task receives a live simulator.
    factory=payoff.data.old.probe.branch_match
    with patch.object(payoff.data.old.probe,"branch_match",factory.__wrapped__):
        ORIGINAL[name](task)


def main(study,jobs):
    sources=[Path(__file__),Path(study.__file__)]
    completed={f.name:payoff.league.v1.filehash(f) for f in sorted((study.RUN/"endings").glob("*.json"))}
    payoff.league.write_locked(study.OUT/"worker-recovery.json",dict(completed=completed,hashes={
        str(f.relative_to(payoff.data.ROOT)):payoff.league.v1.filehash(f) for f in sources}))
    fn=functools.partial(independent,name=study.NAME)
    with patch.object(study,"finish",fn):study.run("endings",jobs)
    assert all(payoff.league.v1.filehash(study.RUN/"endings"/k)==v for k,v in completed.items())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",choices=("payoff","replacement"));p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args();main(payoff if a.study=="payoff" else replacement,a.jobs)

